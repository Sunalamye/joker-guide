//! 遊戲狀態管理

use rand::seq::SliceRandom;
use rand::{rngs::StdRng, Rng, SeedableRng};

use crate::game::{
    standard_deck, Ante, BlindType, BossBlind, Card, Consumable, ConsumableSlots, DeckConfig,
    DeckType, Enhancement, HandLevels, JokerId, JokerSlot, PlanetId, Seal, Shop, SpectralId, Stage, Stake,
    StakeConfig, TarotId,
    Tag, TagId, VoucherEffects, VoucherId, DISCARDS_PER_BLIND, HAND_SIZE, INTEREST_RATE,
    JOKER_SLOTS, MAX_INTEREST, PLAYS_PER_BLIND, SHOP_JOKER_COUNT,
    SHOP_PACK_COUNT, STARTING_MONEY,
};

/// 卡包大小（遊戲：Normal / Jumbo / Mega）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackSize {
    Normal,
    Jumbo,
    Mega,
}

impl PackSize {
    pub fn to_index(self) -> usize {
        self as usize
    }
}

/// 商店裡的卡包
#[derive(Clone, Debug)]
pub struct BoosterPack {
    pub pack_type: BoosterPackType,
    pub cost: i64,
    /// Coupon Tag：這家商店免費
    pub couponed: bool,
    pub pack_size: PackSize,
}

/// 卡包類型
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoosterPackType {
    Arcana,    // Tarot
    Celestial, // Planet
    Spectral,  // Spectral
    Standard,  // 撲克牌
    Buffoon,   // Joker
}

impl BoosterPackType {
    pub fn to_index(self) -> usize {
        self as usize
    }

    /// Celestial 卡包（Astronomer 讓它免費）
    pub fn is_celestial(self) -> bool {
        self == BoosterPackType::Celestial
    }

    /// 轉換為 PackType（舊的卡包表，只剩部分測試使用）
    pub fn to_pack_type(self) -> crate::game::PackType {
        use crate::game::PackType;
        match self {
            BoosterPackType::Arcana => PackType::Arcana,
            BoosterPackType::Celestial => PackType::Celestial,
            BoosterPackType::Spectral => PackType::Spectral,
            BoosterPackType::Standard => PackType::Standard,
            BoosterPackType::Buffoon => PackType::Buffoon,
        }
    }

}

impl BoosterPack {
    /// 遊戲 get_pack：遊戲的 32 種卡包依權重抽（種類 × 大小，見 game.lua 的 booster 表）
    pub fn random(rng: &mut StdRng) -> Self {
        use BoosterPackType::*;
        use PackSize::*;
        const W: [(BoosterPackType, PackSize, f64); 15] = [
            (Arcana, Normal, 4.0),
            (Arcana, Jumbo, 2.0),
            (Arcana, Mega, 0.5),
            (Celestial, Normal, 4.0),
            (Celestial, Jumbo, 2.0),
            (Celestial, Mega, 0.5),
            (Spectral, Normal, 0.6),
            (Spectral, Jumbo, 0.3),
            (Spectral, Mega, 0.07),
            (Standard, Normal, 4.0),
            (Standard, Jumbo, 2.0),
            (Standard, Mega, 0.5),
            (Buffoon, Normal, 1.2),
            (Buffoon, Jumbo, 0.6),
            (Buffoon, Mega, 0.15),
        ];
        let total: f64 = W.iter().map(|w| w.2).sum();
        let mut r = rng.gen::<f64>() * total;
        let mut pick = (Arcana, Normal);
        for (t, z, w) in W {
            if r < w {
                pick = (t, z);
                break;
            }
            r -= w;
        }
        Self::new(pick.0, pick.1)
    }

    pub fn new(pack_type: BoosterPackType, pack_size: PackSize) -> Self {
        let mut p = Self { pack_type, cost: 0, couponed: false, pack_size };
        p.cost = p.base_cost();
        p
    }

    /// 遊戲的價格：Normal $4、Jumbo $6、Mega $8
    pub fn base_cost(&self) -> i64 {
        match self.pack_size {
            PackSize::Normal => 4,
            PackSize::Jumbo => 6,
            PackSize::Mega => 8,
        }
    }

    /// 張數：Arcana / Celestial / Standard 3 / 5 / 5，Spectral / Buffoon 2 / 4 / 4
    pub fn size(&self) -> usize {
        let small = matches!(self.pack_type, BoosterPackType::Spectral | BoosterPackType::Buffoon);
        match (self.pack_size, small) {
            (PackSize::Normal, true) => 2,
            (PackSize::Normal, false) => 3,
            (_, true) => 4,
            (_, false) => 5,
        }
    }

    /// 可以選幾張：Mega 2 張，其他 1 張
    pub fn choose(&self) -> usize {
        if self.pack_size == PackSize::Mega {
            2
        } else {
            1
        }
    }
}

/// 打開中的卡包（遊戲的 TAROT_PACK / PLANET_PACK / … 狀態）
#[derive(Clone, Debug)]
pub struct OpenPack {
    pub pack_type: BoosterPackType,
    pub pack_size: PackSize,
    pub cards: Vec<PackCard>,
    /// 還能選幾張
    pub choose_left: usize,
}

/// 遊戲環境狀態
#[derive(Clone)]
pub struct EnvState {
    pub rng: StdRng,

    // 牌組
    pub deck: Vec<Card>,
    pub hand: Vec<Card>,
    pub discarded: Vec<Card>,
    pub selected_mask: u32,

    // Joker
    pub jokers: Vec<JokerSlot>,
    pub joker_slot_limit: usize,

    // 商店
    pub shop: Shop,

    // 遊戲進度
    pub stage: Stage,
    pub blind_type: Option<BlindType>,
    pub boss_blind: Option<BossBlind>,
    /// HSM-9: 本 Ante 的 Boss（Ante 開始即揭示，供觀測；進入 Boss Blind 時才啟用為 boss_blind）
    pub upcoming_boss: Option<BossBlind>,
    pub ante: Ante,
    pub round: i32,

    // 當前 Blind 狀態
    pub plays_left: i32,
    pub discards_left: i32,
    /// 本 Blind 的分數（遊戲是 double，引擎也用 f64；回報給 Python 時才轉成整數）
    pub score: f64,

    // Boss Blind 追蹤
    pub played_hand_types: Vec<usize>,
    pub first_hand_type: Option<usize>,
    /// 0.6 觀測 power 用：這個 Blind 打出的最高單手分數（進 Blind 時歸零）
    pub best_hand_score_blind: f64,
    /// 0.6：上一個有出過牌的 Blind 的最高單手分數（進 Blind 時從 best_hand_score_blind 接過來）
    pub best_hand_score_prev: f64,

    // 經濟
    pub money: i64,
    pub reward: i64,

    // Tags（跳過 Blind 獲得的獎勵）
    pub tags: Vec<Tag>,

    // 無盡模式
    pub endless_mode: bool,
    pub endless_ante: i32, // Ante 8 之後的額外等級
    /// 0.9：純巨集模式選配 —— 當 selected_mask == 0 時，手牌目標型 Tarot / Spectral 自動挑最佳合法手牌目標
    pub smart_consumable_target: bool,
    /// Hieroglyph / Petroglyph 退回的 Ante（≤ 0），之後打過 Boss 時先補回
    pub ante_shift: i32,

    // 消耗品
    pub consumables: ConsumableSlots,
    pub hand_levels: HandLevels,

    // Voucher
    pub voucher_effects: VoucherEffects,
    /// 商店的 Voucher（這個 Ante 的那張、Voucher Tag 加的；最多 SHOP_VOUCHER_COUNT 張同時出現）
    pub shop_vouchers: Vec<VoucherId>,
    /// 這個 Ante 的 Voucher（遊戲 current_round.voucher）與是否已買
    pub ante_voucher: Option<VoucherId>,
    pub ante_voucher_bought: bool,
    /// 第一家商店的 Buffoon 卡包已經給過
    pub first_shop_buffoon: bool,
    /// 打開中的卡包（有的時候只能選牌 / 跳過）
    pub open_pack: Option<OpenPack>,
    /// Director's Cut：這個 Ante 已經重抽過 Boss
    pub boss_rerolled_this_ante: bool,
    /// 這個 Ante 的 Small / Big Blind 的 Tag（遊戲 round_resets.blind_tags；第一次需要時才擲）
    pub blind_tags: [Option<TagId>; 2],
    /// 整局沒用掉的棄牌（Garbage Tag）
    pub unused_discards: i32,
    /// 整局打過的手數（Handy Tag）
    pub hands_played_run: i32,
    /// Juggle Tag：這一回合手牌 +3
    pub juggle_hand_size: i32,

    // 卡包
    pub shop_packs: Vec<BoosterPack>,

    // 牌組和難度
    pub deck_type: DeckType,
    pub stake: Stake,

    // 統計
    pub episode_step: i32,

    // Run 追蹤（用於 Joker 效果計算）
    pub rerolls_this_run: i32,      // Flash Joker: +2 Mult per reroll
    pub blinds_skipped: i32,        // RedCard: +3 Mult per skip
    pub planets_used_this_run: i32, // Satellite: +$1 per unique Planet used
    pub tarots_used_this_run: i32,  // Fortune_Teller: +1 Mult per Tarot used

    // Blind 追蹤
    pub discards_used_this_blind: i32, // Delayed: +$2 if no discards used
    pub hands_played_this_blind: i32,  // DNA: X2 分數 if first hand

    // Obelisk: 牌型計數（用於確定最常打的牌型）
    pub hand_type_counts: [i32; 13],

    // ---- Boss Blind 狀態（遊戲 1.0.1o 的 Blind 物件）----
    /// 被 Chicot / Luchador / Verdant Leaf 賣 Joker 停用：Boss 仍在（獎勵、觀測照舊），但效果全部失效
    pub boss_disabled: bool,
    /// 這一手 Boss 能力有觸發（Matador 用）
    pub boss_triggered: bool,
    /// The Fish / Crimson Heart：下一次抽牌時觸發
    pub boss_prepped: bool,
    /// The Water 拿走的棄牌數、The Needle 拿走的出牌數（停用時還回去）
    pub boss_discards_sub: i32,
    pub boss_hands_sub: i32,
    /// The Ox 的目標：上一次打過 Boss 時最常打的牌型（遊戲開局是 High Card）
    pub ox_hand: usize,

    /// 每回合的目標牌（遊戲的 current_round.ancient_card / idol_card / castle_card / mail_card，全部 Joker 共用）
    pub targets: RoundTargets,
    /// 開局時牌組張數（Erosion 用）
    pub starting_deck_size: i32,
    /// 測試用：固定所有機率擲骰的值（golden test 對齊遊戲時用）
    pub fixed_roll: Option<f64>,
    /// Gros Michel 已經滅絕（之後商店才會出現 Cavendish）
    pub gros_michel_extinct: bool,

    // Spectral 永久效果
    pub hand_size_modifier: i32, // Ouija/Ectoplasm: 永久手牌大小修改
    /// Ectoplasm 下一次要扣的手牌數（遊戲 ecto_minus：1、2、3…）
    pub ecto_minus: i32,

    // TheFool: 上一張使用的消耗品
    pub last_used_consumable: Option<Consumable>,

    // Observatory: 追蹤使用過 Planet 的牌型 (bitmask)
    pub planet_used_hand_types: u16,

    // Skip Blind 追蹤：最後獲得的 Tag ID (-1 = 無)
    pub last_tag_id: i32,

    // 消耗品追蹤：最後使用的消耗品 ID (-1 = 無)
    pub last_consumable_id: i32,

    // Joker 交易追蹤
    pub last_sold_joker_id: i32,
    /// 0.6：這一步在商店買到的 Joker（-1 = 沒有）；EnvInfo.joker_bought_id
    pub last_bought_joker_id: i32,  // 賣出的 Joker ID (-1 = 無)
    pub last_bought: crate::game::shop::BoughtKind, // 這步買到的商店格（每步開頭歸零的閂鎖）

    /// HSM-10 安全網實際截斷的次數（正常應永遠為 0；不變式 I17 監控「靜默刪除」）
    pub capacity_clamps: u32,

    /// 整手最佳牌型快取（純效能；不影響任何行為）。key = 完整手牌（逐張 Card 相等）+ 6 個 JokerRules 旗標，
    /// 只有 key 完全相同才命中。SELECT 與觀測在同一手牌上重複計算 C(8,5)=56 種組合，這是 Rust 步進的最大熱點。
    /// 只在 &mut 路徑（SELECT / DISCARD 回報牌型）寫入，唯讀路徑（觀測、info）只查詢。
    /// 不變式 I20 在隨機對局中檢查快取結果 == 直接計算。
    pub best_hand_cache: Option<BestHandCache>,

    /// 每個 Boss 已出現（被抽到）的次數：遊戲只從次數最少的 Boss 中抽
    pub boss_appearances: [u16; crate::game::BOSS_BLIND_COUNT],
}

/// 每回合的目標牌（遊戲 current_round 上的值；引擎在設定 Blind 時抽）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundTargets {
    /// Ancient Joker 的花色
    pub ancient_suit: u8,
    /// The Idol 的點數（1..13）與花色
    pub idol_rank: u8,
    pub idol_suit: u8,
    /// Castle 的花色
    pub castle_suit: u8,
    /// Mail-In Rebate 的點數
    pub mail_rank: u8,
}

impl Default for RoundTargets {
    fn default() -> Self {
        RoundTargets { ancient_suit: 0, idol_rank: 1, idol_suit: 0, castle_suit: 0, mail_rank: 1 }
    }
}

/// 見 `EnvState::best_hand_cache`
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct BestHandCache {
    len: u8,
    cards: [Card; HAND_SIZE],
    rules: u8,
    id: crate::game::HandId,
}

fn rules_key(r: &crate::game::JokerRules) -> u8 {
    (r.four_fingers as u8)
        | (r.shortcut as u8) << 1
        | (r.splash as u8) << 2
        | (r.pareidolia as u8) << 3
        | (r.smeared as u8) << 4
        | (r.oops_all_6s as u8) << 5
}

/// 精簡 Debug（proptest 反例輸出用）：只印出決定行為的關鍵欄位
impl std::fmt::Debug for EnvState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnvState")
            .field("stage", &self.stage)
            .field("ante", &self.ante.to_int())
            .field("blind_type", &self.blind_type)
            .field("boss_blind", &self.boss_blind)
            .field("upcoming_boss", &self.upcoming_boss)
            .field("money", &self.money)
            .field("plays_left", &self.plays_left)
            .field("discards_left", &self.discards_left)
            .field("score", &self.score)
            .field("hand", &self.hand)
            .field("selected_mask", &self.selected_mask)
            .field("deck_len", &self.deck.len())
            .field("jokers", &self.jokers.iter().map(|j| j.id).collect::<Vec<_>>())
            .field("consumables", &self.consumables.items())
            .field("episode_step", &self.episode_step)
            .finish()
    }
}

fn rng_from_seed(seed: u64) -> StdRng {
    if seed == 0 {
        StdRng::from_entropy()
    } else {
        StdRng::seed_from_u64(seed)
    }
}

impl EnvState {
    pub fn new(seed: u64) -> Self {
        let rng = rng_from_seed(seed);
        let deck = standard_deck();

        let mut state = Self {
            rng,
            deck,
            hand: Vec::new(),
            discarded: Vec::new(),
            selected_mask: 0,
            jokers: Vec::new(),
            joker_slot_limit: crate::game::BASE_JOKER_SLOTS,
            shop: Shop::new(),
            stage: Stage::PreBlind,
            blind_type: None,
            boss_blind: None,
            upcoming_boss: None,
            ante: Ante::One,
            round: 1,
            plays_left: PLAYS_PER_BLIND,
            discards_left: DISCARDS_PER_BLIND + DeckType::Red.discards_per_blind_modifier(), // 預設 Red Deck
            score: 0.0,
            played_hand_types: Vec::new(),
            first_hand_type: None,
            best_hand_score_blind: 0.0,
            best_hand_score_prev: 0.0,
            money: STARTING_MONEY,
            reward: 0,
            tags: Vec::new(),
            endless_mode: false,
            endless_ante: 0,
            smart_consumable_target: false,
            ante_shift: 0,
            consumables: ConsumableSlots::new(),
            hand_levels: HandLevels::new(),
            voucher_effects: VoucherEffects::new(),
            shop_vouchers: Vec::new(),
            ante_voucher: None,
            ante_voucher_bought: false,
            first_shop_buffoon: false,
            open_pack: None,
            boss_rerolled_this_ante: false,
            blind_tags: [None, None],
            unused_discards: 0,
            hands_played_run: 0,
            juggle_hand_size: 0,
            shop_packs: Vec::new(),
            deck_type: DeckType::Red,
            stake: Stake::White,
            episode_step: 0,
            rerolls_this_run: 0,
            blinds_skipped: 0,
            planets_used_this_run: 0,
            tarots_used_this_run: 0,
            discards_used_this_blind: 0,
            hands_played_this_blind: 0,
            hand_type_counts: [0; 13],
            boss_disabled: false,
            boss_triggered: false,
            boss_prepped: false,
            boss_discards_sub: 0,
            boss_hands_sub: 0,
            ox_hand: 0,
            targets: RoundTargets::default(),
            starting_deck_size: 52,
            fixed_roll: None,
            gros_michel_extinct: false,
            hand_size_modifier: 0,
            ecto_minus: 1,
            last_used_consumable: None,
            planet_used_hand_types: 0,
            last_tag_id: -1,
            last_consumable_id: -1,
            last_sold_joker_id: -1,
            last_bought_joker_id: -1,
            last_bought: crate::game::shop::BoughtKind::Nothing,
            capacity_clamps: 0,
            best_hand_cache: None,
            boss_appearances: [0; crate::game::BOSS_BLIND_COUNT],
        };
        state.roll_upcoming_boss();
        state.roll_ante_tags();
        // 起始 Voucher（Magic Deck 的 Crystal Ball…）之後才算容量，reset 的觀測才對
        state.sync_consumable_capacity();
        state
    }

    /// 創建指定牌組和難度的遊戲
    #[allow(dead_code)]
    pub fn new_with_config(seed: u64, deck_type: DeckType, stake: Stake) -> Self {
        let mut rng = rng_from_seed(seed);
        let deck_config = DeckConfig::from_deck_type(deck_type);
        let stake_config = StakeConfig::from_stake(stake);
        let deck = deck_type.create_deck(&mut rng);
        let deck_len = deck.len() as i32;

        let mut state = Self {
            rng,
            deck,
            hand: Vec::new(),
            discarded: Vec::new(),
            selected_mask: 0,
            jokers: Vec::new(),
            joker_slot_limit: deck_config.joker_slots,
            shop: Shop::new(),
            stage: Stage::PreBlind,
            blind_type: None,
            boss_blind: None,
            upcoming_boss: None,
            ante: Ante::One,
            round: 1,
            plays_left: deck_config.plays_per_blind + stake_config.hand_modifier,
            discards_left: deck_config.discards_per_blind + stake_config.discard_modifier,
            score: 0.0,
            played_hand_types: Vec::new(),
            first_hand_type: None,
            best_hand_score_blind: 0.0,
            best_hand_score_prev: 0.0,
            money: deck_config.starting_money,
            reward: 0,
            tags: Vec::new(),
            endless_mode: false,
            endless_ante: 0,
            smart_consumable_target: false,
            ante_shift: 0,
            consumables: ConsumableSlots::new(),
            hand_levels: HandLevels::new(),
            voucher_effects: VoucherEffects::new(),
            shop_vouchers: Vec::new(),
            ante_voucher: None,
            ante_voucher_bought: false,
            first_shop_buffoon: false,
            open_pack: None,
            boss_rerolled_this_ante: false,
            blind_tags: [None, None],
            unused_discards: 0,
            hands_played_run: 0,
            juggle_hand_size: 0,
            shop_packs: Vec::new(),
            deck_type,
            stake,
            episode_step: 0,
            rerolls_this_run: 0,
            blinds_skipped: 0,
            planets_used_this_run: 0,
            tarots_used_this_run: 0,
            discards_used_this_blind: 0,
            hands_played_this_blind: 0,
            hand_type_counts: [0; 13],
            boss_disabled: false,
            boss_triggered: false,
            boss_prepped: false,
            boss_discards_sub: 0,
            boss_hands_sub: 0,
            ox_hand: 0,
            targets: RoundTargets::default(),
            starting_deck_size: deck_len,
            fixed_roll: None,
            gros_michel_extinct: false,
            hand_size_modifier: 0,
            ecto_minus: 1,
            last_used_consumable: None,
            planet_used_hand_types: 0,
            last_tag_id: -1,
            last_consumable_id: -1,
            last_sold_joker_id: -1,
            last_bought_joker_id: -1,
            last_bought: crate::game::shop::BoughtKind::Nothing,
            capacity_clamps: 0,
            best_hand_cache: None,
            boss_appearances: [0; crate::game::BOSS_BLIND_COUNT],
        };

        // === Deck 特定初始效果 ===
        use crate::game::TarotId;

        // ZodiacDeck: 起始擁有 3 個 Voucher (Tarot Merchant, Planet Merchant, Overstock)
        if deck_type == DeckType::Zodiac {
            state.voucher_effects.grant(VoucherId::Tarot_Merchant);
            state.voucher_effects.grant(VoucherId::Planet_Merchant);
            state.voucher_effects.grant(VoucherId::Overstock);
        }

        // NebulaDeck: 起始擁有 Telescope Voucher，-1 消耗品欄位
        if deck_type == DeckType::Nebula {
            state.voucher_effects.grant(VoucherId::Telescope);
            state.consumables.capacity = state.consumables.capacity.saturating_sub(1);
        }

        // MagicDeck: 起始擁有 Crystal Ball Voucher 和兩張 Fool Tarot
        if deck_type == DeckType::Magic {
            state.voucher_effects.grant(VoucherId::CrystalBall);
            state.consumables.add(Consumable::Tarot(TarotId::TheFool));
            state.consumables.add(Consumable::Tarot(TarotId::TheFool));
        }

        // Ghost Deck：一開始有一張 Hex（商店的 Spectral 權重 2 在 refresh_shop_jokers）
        if deck_type == DeckType::Ghost {
            state.consumables.add(Consumable::Spectral(crate::game::SpectralId::Hex));
        }

        state.roll_upcoming_boss();
        state.roll_ante_tags();
        // 起始 Voucher（Magic Deck 的 Crystal Ball…）之後才算容量，reset 的觀測才對
        state.sync_consumable_capacity();
        state
    }

    /// 創建無盡模式遊戲
    #[allow(dead_code)]
    pub fn new_endless(seed: u64) -> Self {
        let mut state = Self::new(seed);
        state.endless_mode = true;
        state
    }

    /// 創建指定配置的無盡模式遊戲
    #[allow(dead_code)]
    pub fn new_endless_with_config(seed: u64, deck_type: DeckType, stake: Stake) -> Self {
        let mut state = Self::new_with_config(seed, deck_type, stake);
        state.endless_mode = true;
        state
    }

    /// 跳過當前 Blind 並獲得隨機 Tag
    pub fn next_blind(&self) -> BlindType {
        match self.blind_type {
            None => BlindType::Small,
            Some(BlindType::Small) => BlindType::Big,
            Some(BlindType::Big) | Some(BlindType::Boss) => BlindType::Boss,
        }
    }

    /// 遊戲 calculate_reroll_cost：還有免費次數（Chaos the Clown）時 $0；
    /// 否則（D6 Tag 這家商店從 $0 起算，或 $5 − Reroll Surplus / Glut）+ 這家商店已付費 Reroll 的次數
    pub fn current_reroll_cost(&self) -> i64 {
        if self.jokers.iter().any(|j| j.is_active() && j.has_chaos_free_reroll()) {
            0
        } else {
            let base = if self.shop.d6_this_shop { 0 } else { self.voucher_effects.reroll_base() };
            (base + self.shop.reroll_count as i64).max(0)
        }
    }

    pub fn sync_consumable_capacity(&mut self) {
        let base_cap = if self.deck_type == DeckType::Nebula { 1i32 } else { 2i32 };
        // HSM-10: 觀測只有 CONSUMABLE_SLOT_COUNT 個消耗品槽位 → 容量硬上限
        self.consumables.capacity = ((base_cap + self.voucher_effects.extra_consumable_slots).max(0) as usize)
            .min(crate::game::CONSUMABLE_SLOT_COUNT);
    }

    pub fn prune_destroyed_jokers(&mut self) {
        self.jokers.retain(|j| j.enabled);
    }

    /// 計算 Blind 階段當前手牌的最佳牌型索引（供棄牌前後牌型改善獎勵追蹤；非 Blind 階段返回 -1）
    pub fn current_hand_type_id(&self) -> i32 {
        if self.stage != Stage::Blind || self.hand.is_empty() {
            return -1;
        }
        let rules = crate::game::JokerRules::from_jokers(&self.jokers);
        if self.selected_mask > 0 {
            let selected = super::scoring::build_selected_hand(&self.hand, self.selected_mask);
            if !selected.is_empty() {
                return crate::game::score_hand_with_rules(&selected, &rules).id.to_index() as i32;
            }
        }
        // 未選牌時評估當前手牌最佳至多 5 張組合（與 SELECT/DISCARD 回報同一個函數）
        self.best_hand_type_cached(&rules).to_index() as i32
    }

    fn cached_best_hand(&self, rk: u8) -> Option<crate::game::HandId> {
        let n = self.hand.len();
        match self.best_hand_cache {
            Some(c) if c.len as usize == n && c.rules == rk && c.cards[..n] == self.hand[..] => Some(c.id),
            _ => None,
        }
    }

    /// `scoring::best_hand_type(&self.hand, rules)`；快取命中時直接回傳（唯讀，不寫入快取）
    pub fn best_hand_type_cached(&self, rules: &crate::game::JokerRules) -> crate::game::HandId {
        self.cached_best_hand(rules_key(rules))
            .unwrap_or_else(|| crate::game::scoring::best_hand_type(&self.hand, rules))
    }

    /// 同 `best_hand_type_cached`，未命中時計算並寫入快取
    pub fn best_hand_type_memo(&mut self, rules: &crate::game::JokerRules) -> crate::game::HandId {
        let rk = rules_key(rules);
        if let Some(id) = self.cached_best_hand(rk) {
            return id;
        }
        let id = crate::game::scoring::best_hand_type(&self.hand, rules);
        let n = self.hand.len();
        if n > 0 && n <= HAND_SIZE {
            let mut cards = [self.hand[0]; HAND_SIZE];
            cards[..n].copy_from_slice(&self.hand);
            self.best_hand_cache = Some(BestHandCache { len: n as u8, cards, rules: rk, id });
        }
        id
    }

    pub fn clear_step_latches(&mut self) {
        self.last_tag_id = -1;
        self.last_consumable_id = -1;
        self.last_sold_joker_id = -1;
        self.last_bought_joker_id = -1;
        self.last_bought = crate::game::shop::BoughtKind::Nothing;
    }

    pub fn sanitize_selection_mask(&mut self) {
        self.selected_mask &= crate::game::rules::valid_hand_bits(self.hand.len());
    }

    /// 出牌後將選中的手牌移入棄牌堆，並從剩餘牌庫補牌（同關內絕不重洗整副牌）
    pub fn consume_played_and_draw(&mut self, mask: u32) {
        let mut remaining_hand = Vec::with_capacity(self.hand.len());
        for (idx, mut card) in self.hand.drain(..).enumerate() {
            if ((mask >> idx) & 1) == 1 {
                card.face_down = false; // 打出的牌會翻開
                card.forced = false;
                self.discarded.push(card);
            } else {
                remaining_hand.push(card);
            }
        }
        self.hand = remaining_hand;
        self.selected_mask = 0;
        let n = self.draw_count_after_action(self.hand.len());
        self.draw_to_hand(n);
    }

    pub fn skip_blind(&mut self) -> Option<Tag> {
        // upcoming blind 為 Small (None) 或 Big (Some(Small)) 才可跳過；Some(Big) 代表即將打 Boss，不可跳過
        let skipped_blind = match self.blind_type {
            None => BlindType::Small,
            Some(BlindType::Small) => BlindType::Big,
            Some(BlindType::Big) | Some(BlindType::Boss) => return None,
        };

        // 這個 Blind 的 Tag（遊戲在 Ante 開始時就決定好）；Double Tag 照遊戲 add_tag 複製
        let k = if skipped_blind == BlindType::Small { 0 } else { 1 };
        let tag_id = match self.blind_tags[k] {
            Some(t) => t,
            None => {
                let t = super::tag_events::roll_tag(self);
                self.blind_tags[k] = Some(t);
                t
            }
        };
        let tag = Tag::new(tag_id);
        self.last_tag_id = tag_id.to_index() as i32;
        super::tag_events::add_tag(self, tag_id);

        // 記錄剛跳過的關卡（None->Some(Small) 代表即將打 Big；Some(Small)->Some(Big) 代表即將打 Boss）
        self.blind_type = Some(skipped_blind);
        // HSM-9: Boss 已在 Ante 開始時抽選（upcoming_boss），跳過 Big 不再提前啟用 Boss 效果

        // 進入下一輪（跳過的 Blind 不計入 round）
        self.stage = Stage::PreBlind;

        Some(tag)
    }

    /// 0.6 觀測 power 用：（這一關的目標分數——Blind 中就是現在這關、其他時候是下一關，那個 Ante 的 Boss 目標分數）。
    /// Boss 倍數用看得到的 Boss（還沒出現就照一般 Boss 的 2 倍）。打過 Boss 之後的結算與商店（blind_type 還是 Boss，
    /// Ante 要到 NEXT_ROUND 才前進）：下一關是下一個 Ante 的 Small Blind；advance_ante 的每條路都讓 ante_num 加 1，
    /// 下一個 Boss 還沒抽，照 2 倍
    pub fn power_targets(&self) -> (f64, f64) {
        let deck_mult = if self.deck_type.uses_plasma_scoring() { 2.0 } else { 1.0 };
        if self.stage != Stage::Blind && self.blind_type == Some(BlindType::Boss) {
            let base = crate::game::blinds::ante_base_chips(self.ante_num() + 1, self.stake.ante_scaling());
            return ((base * deck_mult).floor(), (base * 2.0 * deck_mult).floor());
        }
        let base = crate::game::blinds::ante_base_chips(self.ante_num(), self.stake.ante_scaling());
        let boss_mult = self.visible_boss().map(|b| b.score_multiplier()).unwrap_or(2.0) as f64;
        let boss = (base * boss_mult * deck_mult).floor();
        let next = if self.stage == Stage::Blind {
            self.required_score()
        } else {
            match self.next_blind() {
                BlindType::Boss => boss,
                b => (base * b.score_multiplier() as f64 * deck_mult).floor(),
            }
        };
        (next, boss)
    }

    pub fn required_score(&self) -> f64 {
        // 遊戲：Ante 基礎 chips（依 Stake 選表；Ante 9 起無盡公式）× Blind 倍數 × Plasma Deck 的 X2
        let ante = self.ante_num();
        let base = crate::game::blinds::ante_base_chips(ante, self.stake.ante_scaling());
        let blind_mult = if self.blind_type == Some(BlindType::Boss) {
            self.boss_blind
                .map(|b| if self.boss_disabled { b.disabled_score_multiplier() } else { b.score_multiplier() })
                .unwrap_or(2.0)
        } else {
            self.blind_type.map(|b| b.score_multiplier()).unwrap_or(1.0)
        } as f64;
        let deck_mult = if self.deck_type.uses_plasma_scoring() { 2.0 } else { 1.0 };
        // 遊戲是 double：無盡模式 Ante 39 起變成無限大（naneinf）
        (base * blind_mult * deck_mult).floor()
    }

    /// 遊戲的 Ante 數字（round_resets.ante）：Ante 列舉 + 無盡模式的額外等級 + Hieroglyph / Petroglyph 的退回（可以到 0 或以下）
    pub fn ante_num(&self) -> i32 {
        self.ante.to_int() + if self.endless_mode { self.endless_ante } else { 0 } + self.ante_shift
    }

    /// 打過 Boss 後進入下一個 Ante。遊戲：打過 Ante 8 的 Boss 就贏（Hieroglyph / Petroglyph 只是把 Ante 往回撥，
    /// 要贏還是得打到 Ante 8）。回傳 false 代表這局贏了
    pub fn advance_ante(&mut self) -> bool {
        if self.ante_num() >= 8 && !self.endless_mode {
            return false;
        }
        // 無盡模式官方通關線：打過 Ante 38 Boss（進入 Ante 39 naneinf）即判通關
        if self.endless_mode && self.ante_num() >= 38 {
            return false;
        }
        if self.ante_shift < 0 {
            // 先補回 Hieroglyph / Petroglyph 退掉的 Ante
            self.ante_shift += 1;
            true
        } else if let Some(next_ante) = self.ante.next() {
            self.ante = next_ante;
            true
        } else if self.endless_mode {
            self.endless_ante += 1;
            true
        } else {
            false
        }
    }

    pub fn deal(&mut self) {
        self.deck.append(&mut self.hand);
        self.deck.append(&mut self.discarded);
        for c in &mut self.deck {
            c.face_down = false;
            c.forced = false;
        }
        self.deck.shuffle(&mut self.rng);
        let hand_size = self.effective_hand_size();
        self.hand = self.deck.drain(0..hand_size.min(self.deck.len())).collect();
        self.selected_mask = 0;
    }

    /// 計算完整獎勵金
    /// 包含：基礎獎勵 + 利息 + 剩餘手牌獎勵 + Gold 卡加成 + Joker 加成
    pub fn calc_reward(&self) -> i64 {
        let blind = self.blind_type.unwrap_or(BlindType::Small);

        // 基礎獎勵（根據 Blind 類型）
        // Red Stake 及以上：Small Blind 不給基礎獎勵
        let base = if blind == BlindType::Small && !self.stake.small_blind_gives_reward() {
            0
        } else {
            blind.reward_for(self.boss_blind)
        };

        // 利息（遊戲）：持有 $5 以上時，每 $5 給 $1（To the Moon 每張再 +$1），最多算到 $25
        //（Seed Money $50、Money Tree $100）。Green Deck 沒有利息；負債時沒有利息
        let interest = if self.deck_type.disables_interest() || self.money < 5 {
            0
        } else {
            let cap = if self.voucher_effects.has(VoucherId::MoneyTree) {
                100
            } else if self.voucher_effects.has(VoucherId::SeedMoney) {
                50
            } else {
                25
            };
            let per = 1 + self
                .jokers
                .iter()
                .filter(|j| j.is_active() && j.id == crate::game::JokerId::ToTheMoon)
                .count() as i64;
            per * (self.money / 5).min(cap / 5)
        };

        // 剩餘出牌獎勵
        // Green Deck: 每剩餘手牌 +$2（預設 $1）
        let money_per_hand = self.deck_type.money_per_remaining_hand();
        let hand_bonus = self.plays_left as i64 * money_per_hand;
        // Green Deck：另外每剩餘一次棄牌 +$1（遊戲）
        let discard_bonus = if self.deck_type == DeckType::Green { self.discards_left.max(0) as i64 } else { 0 };

        // （Gold 牌的 $3 在回合結束時直接給，見 joker_events::held_cards_end_of_round）
        let joker_bonus = self.calc_joker_money_bonus();

        base + interest + hand_bonus + discard_bonus + joker_bonus
    }

    /// 計算 Joker 金幣加成（回合結束時）
    ///
    /// 包含所有在回合結束時給予金幣的 Joker：
    /// - Banner: 每剩餘棄牌 +$2
    /// - GoldenJoker: +$4
    /// - ToTheMoon: 持有 $5+ 時 +$1
    /// - CloudNine: 牌組中每張 9 +$1
    /// - Rocket: +$1（會隨時間縮放）
    /// - Satellite: 每使用過的 Planet +$1
    /// - Delayed: 此 Blind 沒有棄牌時 +$2
    /// - Golden_Ticket: 手牌中每張 Gold 卡 +$3（已在 gold_card_money 中）
    fn calc_joker_money_bonus(&self) -> i64 {
        super::joker_events::dollar_bonus(self)
    }

    /// 遊戲 set_cost：所有牌重新定價（進商店、買了 Clearance Sale / Liquidation 之後）。
    /// 商店 Joker、卡包、持有 Joker 的售價都跟著折扣變；Astronomer 讓 Celestial 卡包免費
    pub fn reprice_all(&mut self) {
        for i in 0..self.shop.items.len() {
            self.shop.items[i].cost =
                if self.shop.items[i].couponed { 0 } else { self.shop_item_price(&self.shop.items[i]) };
            if self.shop.items[i].is_joker() {
                let mut j = self.shop.items[i].joker.clone();
                self.set_joker_sell_value(&mut j);
                self.shop.items[i].joker = j;
            }
        }
        let astronomer = self.has_joker(JokerId::Astronomer);
        for pack in &mut self.shop_packs {
            pack.cost = if pack.couponed || (astronomer && pack.pack_type.is_celestial()) {
                0
            } else {
                self.voucher_effects.price(pack.base_cost(), 0)
            };
        }
        for k in 0..self.jokers.len() {
            let mut j = self.jokers[k].clone();
            self.set_joker_sell_value(&mut j);
            self.jokers[k].sell_value = j.sell_value;
        }
    }

    /// 遊戲 set_cost 的 Joker 價格：Rental $1；否則 max(1, ⌊(基礎 + 版本 + 0.5) × (100 − 折扣%) / 100⌋)，
    /// 版本加價 Foil +2、Holographic +3、Polychrome +5、Negative +5
    pub fn joker_price(&self, j: &JokerSlot) -> i64 {
        if j.is_rental {
            return 1;
        }
        // Joker 的 Negative 是另一個旗標（edition 欄位不會是 Negative）
        let edition = j.edition.extra_cost() + if j.is_negative { 5 } else { 0 };
        self.voucher_effects.price(j.id.base_cost(), edition)
    }

    /// 遊戲 set_cost 的售價：max(1, ⌊價格 / 2⌋) + extra_value（Egg、Gift Card）
    pub fn set_joker_sell_value(&self, j: &mut JokerSlot) {
        j.sell_value = (self.joker_price(j) / 2).max(1) + j.extra_value;
    }

    /// 遊戲 poll_edition（一般機率）：Negative 0.3%（不受 Hone / Glow Up 影響）、
    /// Polychrome 0.6% × rate、Holographic 2% × rate、Foil 4% × rate（rate：Hone 2、Glow Up 4）
    pub fn poll_joker_edition(&mut self, j: &mut JokerSlot) {
        let r: f64 = self.rng.gen();
        let rate = self.voucher_effects.edition_rate;
        if r > 1.0 - 0.003 {
            j.is_negative = true;
        } else if r > 1.0 - 0.006 * rate {
            j.edition = crate::game::Edition::Polychrome;
        } else if r > 1.0 - 0.02 * rate {
            j.edition = crate::game::Edition::Holographic;
        } else if r > 1.0 - 0.04 * rate {
            j.edition = crate::game::Edition::Foil;
        }
    }

    /// 遊戲 create_card('Joker')：新 Joker 都擲版本，再定售價（Judgement、Riff-raff、Wraith、The Soul、卡包、商店…）
    pub fn create_joker(&mut self, id: JokerId) -> JokerSlot {
        let mut j = JokerSlot::new(id);
        self.poll_joker_edition(&mut j);
        self.set_joker_sell_value(&mut j);
        j
    }

    pub fn refresh_shop(&mut self) {
        self.shop.reset_reroll();
        self.sync_consumable_capacity();

        // （Chaos the Clown 的遊戲效果是每家商店 1 次免費 Reroll，見 current_reroll_cost；
        //  舊版「商店只顯示 1 個 Joker」是自創的，已移除）
        self.refresh_shop_jokers();

        self.apply_shop_stickers();

        // Voucher：每個 Ante 一張（遊戲 current_round.voucher），買掉之前每家商店都是同一張
        if self.ante_voucher.is_none() && !self.ante_voucher_bought {
            self.ante_voucher =
                VoucherId::random_available(&mut self.rng, &self.voucher_effects.owned);
        }
        self.shop_vouchers = if self.ante_voucher_bought { Vec::new() } else { self.ante_voucher.into_iter().collect() };

        // 生成卡包
        self.shop_packs.clear();
        for _ in 0..SHOP_PACK_COUNT {
            // 遊戲：整局第一家商店的第一個卡包一定是 Buffoon
            let mut p = BoosterPack::random(&mut self.rng);
            if !self.first_shop_buffoon {
                self.first_shop_buffoon = true;
                p = BoosterPack::new(BoosterPackType::Buffoon, PackSize::Normal);
            }
            self.shop_packs.push(p);
        }
        self.reprice_all();
    }

    /// 商店 Joker 的貼紙（遊戲 create_card）：Black 起 Eternal、Orange 起 Perishable（同一次擲骰：>0.7 Eternal、
    /// 0.4–0.7 Perishable，互斥，且要該 Joker 相容），Gold 起另擲 Rental（>0.7；Rental 售價 $1，每回合結束 -$3）
    fn apply_shop_stickers(&mut self) {
        for i in 0..self.shop.items.len() {
            if !self.shop.items[i].is_joker() {
                continue;
            }
            let mut joker = self.shop.items[i].joker.clone();
            roll_stickers(&mut self.rng, self.stake, &mut joker);
            self.shop.items[i].cost = self.joker_price(&joker);
            self.set_joker_sell_value(&mut joker);
            self.shop.items[i].joker = joker;
        }
    }

    /// Buffoon 卡包裡拿到的 Joker 也會擲貼紙（遊戲對商店與卡包的 Joker 都擲）
    pub fn roll_pack_joker_stickers(&mut self, joker: &mut JokerSlot) {
        roll_stickers(&mut self.rng, self.stake, joker);
        // Rental 的價格是 $1，售價跟著價格算：max(1, ⌊1/2⌋) = $1
        self.set_joker_sell_value(joker);
    }

    /// 回合結束（打過 Blind、結算前）的貼紙效果，與遊戲的 end_round 相同：
    /// Rental 每張 -$3（可以變成負數，不會摧毀）；Perishable 倒數，歸零時停用（留在槽位，不是摧毀）
    pub fn end_of_round_stickers(&mut self) {
        let rentals = self.jokers.iter().filter(|j| j.enabled && j.is_rental).count() as i64;
        self.money -= 3 * rentals;
        for j in &mut self.jokers {
            if j.enabled && j.is_perishable && j.perishable_rounds > 0 {
                j.perishable_rounds -= 1;
                if j.perishable_rounds == 0 {
                    j.debuffed = true;
                }
            }
        }
    }

    /// 商店卡片格數：2，Overstock / Overstock Plus 各 +1（遊戲 change_shop_size）
    pub fn shop_slot_count(&self) -> usize {
        (2 + self.voucher_effects.extra_shop_joker_slots.max(0) as usize).min(SHOP_JOKER_COUNT)
    }

    /// 遊戲 create_card_for_shop：每格依權重抽種類 —— Joker 20、Tarot 4（Tarot Merchant 9.6、Tycoon 32）、
    /// Planet 4（Planet Merchant / Tycoon 同）、撲克牌 0（Magic Trick / Illusion 4）、Spectral 0（Ghost Deck 2）。
    /// Joker：池不含已持有的與這家商店已出現的（Showman 例外）、pool flag、強化門檻，並擲版本；
    /// 消耗品：池不含已持有的與這家商店已出現的；撲克牌：Illusion 時 40% 有強化、20% 有版本
    fn refresh_shop_jokers(&mut self) {
        use crate::game::shop::{ShopCard, ShopItem};
        self.shop.items.clear();
        let v = &self.voucher_effects;
        let tarot = if v.has(VoucherId::Tarot_Tycoon) { 32.0 } else if v.has(VoucherId::Tarot_Merchant) { 9.6 } else { 4.0 };
        let planet =
            if v.has(VoucherId::Planet_Tycoon) { 32.0 } else if v.has(VoucherId::Planet_Merchant) { 9.6 } else { 4.0 };
        let playing = if v.has(VoucherId::Magic_Trick) || v.has(VoucherId::Illusion) { 4.0 } else { 0.0 };
        let spectral = if self.deck_type == DeckType::Ghost { 2.0 } else { 0.0 };
        let illusion = v.has(VoucherId::Illusion);
        let weights = [20.0, tarot, planet, playing, spectral];
        let total: f64 = weights.iter().sum();
        let mut seen: Vec<JokerId> = Vec::new();
        let mut seen_c: Vec<Consumable> = Vec::new();
        for _ in 0..self.shop_slot_count() {
            let mut r = self.rng.gen::<f64>() * total;
            let mut kind = 0;
            for (k, w) in weights.iter().enumerate() {
                if r < *w {
                    kind = k;
                    break;
                }
                r -= w;
            }
            let item = match kind {
                0 => {
                    let exclude = self.joker_exclusions(&seen);
                    let Some(id) = JokerId::roll_offerable(&mut self.rng, &exclude) else { continue };
                    seen.push(id);
                    let joker = self.create_joker(id);
                    ShopItem { joker, cost: 0, couponed: false, other: None }
                }
                1 | 2 | 4 => {
                    let k = match kind {
                        1 => ConsumableKind::Tarot,
                        2 => ConsumableKind::Planet,
                        _ => ConsumableKind::Spectral,
                    };
                    let c = self.roll_consumable(k, &seen_c);
                    seen_c.push(c);
                    ShopItem {
                        joker: JokerSlot::new(JokerId::Joker),
                        cost: 0,
                        couponed: false,
                        other: Some(ShopCard::Consumable(c)),
                    }
                }
                _ => {
                    let mut c = Card::new(self.rng.gen_range(1..=13), self.rng.gen_range(0..4));
                    if illusion && self.rng.gen::<f64>() > 0.6 {
                        const ENH: [Enhancement; 8] = [
                            Enhancement::Bonus,
                            Enhancement::Mult,
                            Enhancement::Wild,
                            Enhancement::Glass,
                            Enhancement::Steel,
                            Enhancement::Stone,
                            Enhancement::Gold,
                            Enhancement::Lucky,
                        ];
                        c.enhancement = ENH[self.rng.gen_range(0..ENH.len())];
                    }
                    if illusion && self.rng.gen::<f64>() > 0.8 {
                        c.edition = self.roll_guaranteed_edition();
                    }
                    ShopItem {
                        joker: JokerSlot::new(JokerId::Joker),
                        cost: 0,
                        couponed: false,
                        other: Some(ShopCard::Playing(c)),
                    }
                }
            };
            self.shop.items.push(item);
        }
        for i in 0..self.shop.items.len() {
            let c = self.shop_item_price(&self.shop.items[i]);
            self.shop.items[i].cost = c;
        }
    }

    /// 遊戲 set_cost：Joker 見 joker_price；Tarot / Planet $3、Spectral $4（Astronomer 時 Planet 免費）；
    /// 撲克牌 $1 + 版本加價；都套用折扣（最少 $1）
    pub fn shop_item_price(&self, item: &crate::game::shop::ShopItem) -> i64 {
        use crate::game::shop::ShopCard;
        match &item.other {
            None => self.joker_price(&item.joker),
            Some(ShopCard::Consumable(c)) => self.consumable_price(c, 0),
            Some(ShopCard::Playing(card)) => self.voucher_effects.price(1, card.edition.extra_cost()),
        }
    }

    /// 消耗品的價格（遊戲 set_cost）：Tarot / Planet $3、Spectral $4，加版本加價後套折扣；
    /// Astronomer 讓 Planet 變 $0（在版本加價之後）
    fn consumable_price(&self, c: &Consumable, extra: i64) -> i64 {
        match c {
            Consumable::Planet(_) if self.has_joker(JokerId::Astronomer) => 0,
            Consumable::Spectral(_) => self.voucher_effects.price(4, extra),
            _ => self.voucher_effects.price(3, extra),
        }
    }

    /// 消耗品的售價：max(1, ⌊價格 / 2⌋) + Gift Card 加的值（遊戲 set_cost）
    pub fn consumable_sell_value(&self, i: usize) -> i64 {
        let Some(c) = self.consumables.items().get(i) else { return 0 };
        // 遊戲 set_cost：Negative 版本多 $5；Astronomer 讓 Planet 變 $0
        let extra = if self.consumables.is_negative(i) { crate::game::Edition::Negative.extra_cost() } else { 0 };
        let price = self.consumable_price(c, extra);
        (price / 2).max(1) + self.consumables.extra_value(i)
    }

    /// 持有啟用中的 Showman（Ring_Master）：所有生成 Joker 的地方都允許重複
    pub fn has_showman(&self) -> bool {
        self.jokers.iter().any(|j| j.is_active() && j.id == JokerId::Ring_Master)
    }

    /// 遊戲 create_card 的消耗品池（get_current_pool）：
    /// 已持有的不再出現（Showman 例外；`also` 是還存在的其他牌，例如正在使用的那張）；
    /// Planet X / Ceres / Eris 要先打過對應牌型；Spectral 池不含 Black Hole 與 The Soul；
    /// 池是空的時候遊戲給 Strength / Pluto / Incantation。
    pub fn consumable_pool(&self, kind: ConsumableKind, also: &[Consumable]) -> Vec<Consumable> {
        let showman = self.has_showman();
        let owned = |c: &Consumable| !showman && (self.consumables.items().contains(c) || also.contains(c));
        let mut pool: Vec<Consumable> = match kind {
            ConsumableKind::Tarot => TarotId::all().iter().map(|&t| Consumable::Tarot(t)).collect(),
            ConsumableKind::Planet => PlanetId::all()
                .iter()
                .filter(|p| {
                    !matches!(p, PlanetId::PlanetX | PlanetId::Ceres | PlanetId::Eris)
                        || self.hand_type_counts[p.hand_type_index()] > 0
                })
                .map(|&p| Consumable::Planet(p))
                .collect(),
            ConsumableKind::Spectral => SpectralId::all()
                .iter()
                .filter(|s| !matches!(s, SpectralId::BlackHole | SpectralId::TheSoul))
                .map(|&s| Consumable::Spectral(s))
                .collect(),
        };
        pool.retain(|c| !owned(c));
        if pool.is_empty() {
            pool.push(match kind {
                ConsumableKind::Tarot => Consumable::Tarot(TarotId::Strength),
                ConsumableKind::Planet => Consumable::Planet(PlanetId::Pluto),
                ConsumableKind::Spectral => Consumable::Spectral(SpectralId::Incantation),
            });
        }
        pool
    }

    /// 卡包裡的消耗品（遊戲 create_card 的 soulable）：Tarot / Spectral 0.3% 是 The Soul，
    /// Planet / Spectral 0.3% 是 Black Hole（已持有或已在包裡就不會，Showman 例外）；其餘照池
    pub fn roll_pack_consumable(&mut self, kind: ConsumableKind, also: &[Consumable]) -> Consumable {
        let showman = self.has_showman();
        let free = |s: &Self, c: Consumable| showman || !(s.consumables.items().contains(&c) || also.contains(&c));
        let mut forced = None;
        if matches!(kind, ConsumableKind::Tarot | ConsumableKind::Spectral) {
            let soul = Consumable::Spectral(SpectralId::TheSoul);
            if free(self, soul) && self.rng.gen::<f64>() > 0.997 {
                forced = Some(soul);
            }
        }
        if matches!(kind, ConsumableKind::Planet | ConsumableKind::Spectral) {
            let bh = Consumable::Spectral(SpectralId::BlackHole);
            if free(self, bh) && self.rng.gen::<f64>() > 0.997 {
                forced = Some(bh);
            }
        }
        match forced {
            Some(c) => c,
            None => self.roll_consumable(kind, also),
        }
    }

    /// 遊戲 Card:open 的卡包內容（`size` 張）：
    /// Arcana（Omen Globe 時每張 20% 改成 Spectral）、Celestial（Telescope 時第一張是最常打牌型的 Planet）、
    /// Spectral、Standard（40% 有強化；版本機率 ×2 不含 Negative；20% 有封印，四種各 1/4）、Buffoon（同商店的 Joker）
    pub fn roll_pack_contents(&mut self, kind: BoosterPackType, size: usize) -> Vec<PackCard> {
        let mut out: Vec<PackCard> = Vec::with_capacity(size);
        let held = |out: &Vec<PackCard>| -> Vec<Consumable> {
            out.iter().filter_map(|c| if let PackCard::Consumable(x) = c { Some(*x) } else { None }).collect()
        };
        for i in 0..size {
            let card = match kind {
                BoosterPackType::Arcana => {
                    let also = held(&out);
                    let spectral = self.voucher_effects.has(VoucherId::OmenGlobe) && self.rng.gen::<f64>() > 0.8;
                    let k = if spectral { ConsumableKind::Spectral } else { ConsumableKind::Tarot };
                    PackCard::Consumable(self.roll_pack_consumable(k, &also))
                }
                BoosterPackType::Celestial => {
                    let also = held(&out);
                    match (i == 0 && self.voucher_effects.has(VoucherId::Telescope)).then(|| self.most_played_planet()).flatten() {
                        Some(p) => PackCard::Consumable(Consumable::Planet(p)),
                        None => PackCard::Consumable(self.roll_pack_consumable(ConsumableKind::Planet, &also)),
                    }
                }
                BoosterPackType::Spectral => {
                    let also = held(&out);
                    PackCard::Consumable(self.roll_pack_consumable(ConsumableKind::Spectral, &also))
                }
                BoosterPackType::Standard => PackCard::Playing(self.roll_standard_card()),
                BoosterPackType::Buffoon => {
                    let seen: Vec<JokerId> =
                        out.iter().filter_map(|c| if let PackCard::Joker(j) = c { Some(j.id) } else { None }).collect();
                    let exclude = self.joker_exclusions(&seen);
                    match JokerId::roll_offerable(&mut self.rng, &exclude) {
                        Some(id) => {
                            let mut j = self.create_joker(id);
                            self.roll_pack_joker_stickers(&mut j);
                            PackCard::Joker(j)
                        }
                        None => continue,
                    }
                }
            };
            out.push(card);
        }
        out
    }

    /// Telescope：打過次數最多的牌型的 Planet（同票時取牌型表中較高的）；還沒打過任何牌型時沒有
    pub fn most_played_planet(&self) -> Option<PlanetId> {
        // 遊戲 handlist 的順序：Flush Five → … → High Card
        const ORDER: [usize; 12] = [12, 11, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0];
        let mut best: Option<(usize, i32)> = None;
        for &h in &ORDER {
            let n = self.hand_type_counts[h];
            if n > best.map(|b| b.1).unwrap_or(0) {
                best = Some((h, n));
            }
        }
        best.and_then(|(h, _)| PlanetId::from_hand_type_index(h))
    }

    /// Standard 卡包的一張牌
    pub fn roll_standard_card(&mut self) -> Card {
        let enhanced = self.rng.gen::<f64>() > 0.6;
        let mut c = Card::new(self.rng.gen_range(1..=13), self.rng.gen_range(0..4));
        if enhanced {
            const ENH: [Enhancement; 8] = [
                Enhancement::Bonus,
                Enhancement::Mult,
                Enhancement::Wild,
                Enhancement::Glass,
                Enhancement::Steel,
                Enhancement::Stone,
                Enhancement::Gold,
                Enhancement::Lucky,
            ];
            c.enhancement = ENH[self.rng.gen_range(0..ENH.len())];
        }
        // poll_edition(mod 2, 不含 Negative)
        let r: f64 = self.rng.gen();
        let rate = 2.0 * self.voucher_effects.edition_rate;
        c.edition = if r > 1.0 - 0.006 * rate {
            crate::game::Edition::Polychrome
        } else if r > 1.0 - 0.02 * rate {
            crate::game::Edition::Holographic
        } else if r > 1.0 - 0.04 * rate {
            crate::game::Edition::Foil
        } else {
            crate::game::Edition::Base
        };
        if self.rng.gen::<f64>() > 0.8 {
            let t: f64 = self.rng.gen();
            c.seal = if t > 0.75 {
                Seal::Red
            } else if t > 0.5 {
                Seal::Blue
            } else if t > 0.25 {
                Seal::Gold
            } else {
                Seal::Purple
            };
        }
        c
    }

    /// 從消耗品池抽一張（均勻）
    pub fn roll_consumable(&mut self, kind: ConsumableKind, also: &[Consumable]) -> Consumable {
        let pool = self.consumable_pool(kind, also);
        pool[self.rng.gen_range(0..pool.len())]
    }

    /// 有空位時產生一張消耗品放進消耗品欄；回傳是否放入
    pub fn create_consumable(&mut self, kind: ConsumableKind, also: &[Consumable]) -> bool {
        if self.consumables.is_full() {
            return false;
        }
        let c = self.roll_consumable(kind, also);
        self.consumables.add(c)
    }

    /// 隨機生成 Joker 時要排除的 id：已持有的（加上 `extra`），有 Showman 時不排除
    pub fn joker_exclusions(&self, extra: &[JokerId]) -> Vec<JokerId> {
        let mut v: Vec<JokerId> = if self.has_showman() {
            Vec::new()
        } else {
            self.jokers.iter().map(|j| j.id).chain(extra.iter().copied()).collect()
        };
        // 遊戲的 pool flag：Gros Michel 滅絕前不會出現 Cavendish，滅絕後不再出現 Gros Michel
        v.push(if self.gros_michel_extinct { JokerId::Gros_Michel } else { JokerId::Cavendish });
        // 遊戲的 enhancement_gate：牌組裡沒有對應強化的牌時不會出現
        let has = |e: Enhancement| {
            self.deck
                .iter()
                .chain(self.hand.iter())
                .chain(self.discarded.iter())
                .any(|c| c.enhancement == e)
        };
        for (j, e) in [
            (JokerId::SteelJoker, Enhancement::Steel),
            (JokerId::Stone, Enhancement::Stone),
            (JokerId::Lucky_Cat, Enhancement::Lucky),
            (JokerId::Ticket, Enhancement::Gold),
            (JokerId::GlassJoker, Enhancement::Glass),
        ] {
            if !has(e) {
                v.push(j);
            }
        }
        v
    }

    /// Reroll 商店（增加 reroll 計數並刷新 Joker）
    /// Voucher 和卡包不會被 reroll 影響
    pub fn reroll_shop(&mut self) {
        self.refresh_shop_jokers();
        self.apply_shop_stickers();
    }

    /// TheHook: 隨機棄 2 張手牌
    pub fn apply_hook_discard(&mut self) -> Vec<Card> {
        // 遊戲：按下出牌時，從留在手上的牌隨機棄 2 張（不補牌；出牌結算後照常補）
        let mut out = Vec::new();
        for _ in 0..2 {
            if self.hand.is_empty() {
                break;
            }
            let idx = self.rng.gen_range(0..self.hand.len());
            let mut card = self.hand.remove(idx);
            card.face_down = false;
            card.forced = false;
            self.discarded.push(card);
            out.push(card);
        }
        out
    }

    // ================================================================
    // Boss Blind（稽核 L；行為依遊戲 1.0.1o，以自己的話描述）
    // ================================================================

    /// 目前生效的 Boss（在 Boss Blind 裡且沒被停用）
    pub fn active_boss(&self) -> Option<BossBlind> {
        if self.boss_disabled || self.blind_type != Some(BlindType::Boss) || self.stage != Stage::Blind {
            None
        } else {
            self.boss_blind
        }
    }

    /// 擲一次 [0, 1) 的機率骰（測試可用 fixed_roll 固定）
    pub fn roll(&mut self) -> f64 {
        match self.fixed_roll {
            Some(r) => r,
            None => self.rng.gen::<f64>(),
        }
    }

    /// 遊戲的「一般機率」：每張 Oops! All 6s 加倍
    pub fn probability_normal(&self) -> f64 {
        let n = self.jokers.iter().filter(|j| j.is_active() && j.id == JokerId::OopsAll6s).count();
        (1u64 << n.min(20)) as f64
    }

    fn has_active_joker(&self, id: JokerId) -> bool {
        self.jokers.iter().any(|j| j.is_active() && j.id == id)
    }

    /// 這張牌現在是否被 Boss debuff。
    /// 花色 Boss 看「算不算這個花色」：Wild 算所有花色；Smeared 讓紅心/方塊、黑桃/梅花互通；Stone 沒有花色
    pub fn boss_debuffs_card(&self, card: &Card) -> bool {
        let Some(boss) = self.active_boss() else { return false };
        if boss == BossBlind::Verdant {
            return true;
        }
        if let Some(suit) = boss.debuffed_suit() {
            if card.enhancement != Enhancement::Stone {
                if card.enhancement == Enhancement::Wild || card.suit == suit {
                    return true;
                }
                if self.has_active_joker(JokerId::Smeared) && (card.suit == 1 || card.suit == 2) == (suit == 1 || suit == 2) {
                    return true;
                }
            }
            return false;
        }
        if boss == BossBlind::ThePlant {
            // 遊戲的 is_face(from_boss)：不看 debuff；Stone 沒有點數；Pareidolia 時每張牌都算
            return self.has_active_joker(JokerId::Pareidolia) || matches!(crate::game::jokers::id(card), Some(11..=13));
        }
        if boss == BossBlind::ThePillar {
            return card.played_this_ante;
        }
        false
    }

    /// 重新計算所有牌的 debuff（遊戲在設定 Blind、停用 Blind、加入新牌時都會重算）
    pub fn refresh_card_debuffs(&mut self) {
        let flags: Vec<bool> = self.hand.iter().map(|c| self.boss_debuffs_card(c)).collect();
        for (c, d) in self.hand.iter_mut().zip(flags) {
            c.debuffed = d;
        }
        let flags: Vec<bool> = self.deck.iter().map(|c| self.boss_debuffs_card(c)).collect();
        for (c, d) in self.deck.iter_mut().zip(flags) {
            c.debuffed = d;
        }
        let flags: Vec<bool> = self.discarded.iter().map(|c| self.boss_debuffs_card(c)).collect();
        for (c, d) in self.discarded.iter_mut().zip(flags) {
            c.debuffed = d;
        }
    }

    /// 抽到手上的牌是否維持面朝下（遊戲的 stay_flipped）
    fn stays_face_down(&mut self, card: &Card) -> bool {
        match self.active_boss() {
            Some(BossBlind::TheWheel) => self.rng.gen::<f64>() < self.probability_normal() / 7.0,
            Some(BossBlind::TheHouse) => self.hands_played_this_blind == 0 && self.discards_used_this_blind == 0,
            Some(BossBlind::TheMark) => {
                self.has_active_joker(JokerId::Pareidolia) || matches!(crate::game::jokers::id(card), Some(11..=13))
            }
            Some(BossBlind::TheFish) => self.boss_prepped,
            _ => false,
        }
    }

    /// 出牌或棄牌後要補幾張。The Serpent：出過牌或棄過牌後固定 3 張（不看手牌上限）
    pub fn draw_count_after_action(&self, hand_len: usize) -> usize {
        if self.active_boss() == Some(BossBlind::TheSerpent)
            && (self.hands_played_this_blind > 0 || self.discards_used_this_blind > 0)
        {
            // 手牌不可超過觀測的 HAND_SIZE 格（不變式 I17）
            return 3usize.min(HAND_SIZE.saturating_sub(hand_len));
        }
        self.effective_hand_size().saturating_sub(hand_len)
    }

    /// 從牌庫抽 n 張到手上，套用 Boss 的翻面規則，最後做「抽完牌」的 Boss 效果
    pub fn draw_to_hand(&mut self, n: usize) {
        for _ in 0..n {
            let Some(mut card) = self.deck.pop() else { break };
            card.face_down = self.stays_face_down(&card);
            card.forced = false;
            card.debuffed = self.boss_debuffs_card(&card);
            self.hand.push(card);
        }
        self.after_draw();
    }

    /// 遊戲的 drawn_to_hand：Cerulean Bell 強制選一張；Crimson Heart 換一張被 debuff 的 Joker
    pub fn after_draw(&mut self) {
        match self.active_boss() {
            Some(BossBlind::Cerulean) => {
                if !self.hand.is_empty() && !self.hand.iter().any(|c| c.forced) {
                    let i = self.rng.gen_range(0..self.hand.len());
                    self.hand[i].forced = true;
                }
            }
            Some(BossBlind::Crimson) if self.boss_prepped && !self.jokers.is_empty() => {
                let few = self.jokers.len() < 2;
                let candidates: Vec<usize> = self
                    .jokers
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| few || !(j.debuffed || j.boss_debuffed))
                    .map(|(i, _)| i)
                    .collect();
                for j in &mut self.jokers {
                    j.boss_debuffed = false;
                }
                if !candidates.is_empty() {
                    let i = candidates[self.rng.gen_range(0..candidates.len())];
                    self.jokers[i].boss_debuffed = true;
                }
            }
            _ => {}
        }
        self.boss_prepped = false;
    }

    /// Cerulean Bell：選牌一定包含被強制的那張（最多 5 張時捨去索引最大的其他牌）
    pub fn apply_forced_selection(&self, mask: u32) -> u32 {
        let Some(fi) = self.hand.iter().position(|c| c.forced) else { return mask };
        let forced_bit = 1u32 << fi;
        let mut m = mask | forced_bit;
        while m.count_ones() > 5 {
            let top = 31 - (m & !forced_bit).leading_zeros();
            m &= !(1u32 << top);
        }
        m
    }

    /// 停用 Boss（遊戲的 Blind:disable）：還回 The Water 的棄牌與 The Needle 的出牌、翻回所有牌與 Joker、
    /// 解除 debuff、Manacle 多抽 1 張；Wall / Violet Vessel 的分數由 required_score 依 boss_disabled 降低
    pub fn disable_boss(&mut self) {
        if self.boss_disabled || self.blind_type != Some(BlindType::Boss) || self.boss_blind.is_none() {
            return;
        }
        let boss = self.boss_blind.unwrap();
        self.boss_disabled = true;
        for j in &mut self.jokers {
            j.face_down = false;
            j.boss_debuffed = false;
        }
        match boss {
            BossBlind::TheWater => {
                self.discards_left += self.boss_discards_sub;
                self.boss_discards_sub = 0;
            }
            BossBlind::TheNeedle => {
                self.plays_left += self.boss_hands_sub;
                self.boss_hands_sub = 0;
            }
            BossBlind::TheWheel | BossBlind::TheHouse | BossBlind::TheMark | BossBlind::TheFish => {
                for c in &mut self.hand {
                    c.face_down = false;
                }
            }
            BossBlind::Cerulean => {
                for c in &mut self.hand {
                    c.forced = false;
                }
            }
            _ => {}
        }
        self.refresh_card_debuffs();
        if boss == BossBlind::TheManacle && self.stage == Stage::Blind {
            let n = (1usize).min(HAND_SIZE.saturating_sub(self.hand.len()));
            self.draw_to_hand(n);
        }
    }

    /// Blind 結束（打過或輸掉）時清掉 Boss 留下的狀態；打過 Boss 時還要清 The Pillar 的記錄並更新 The Ox 的目標
    pub fn end_blind_boss_state(&mut self, boss_defeated: bool) {
        for j in &mut self.jokers {
            j.face_down = false;
            j.boss_debuffed = false;
        }
        // 牌的 debuff 留到下一個 Blind 設定時才重算：回合結束時手上被 debuff 的 Gold 牌 / Blue Seal 不給效果
        for c in self.hand.iter_mut().chain(self.deck.iter_mut()).chain(self.discarded.iter_mut()) {
            c.face_down = false;
            c.forced = false;
            if boss_defeated {
                c.played_this_ante = false;
            }
        }
        if boss_defeated {
            // 遊戲：打過 Boss 時記下最常打的牌型（Royal Flush 在遊戲裡就是 Straight Flush）。
            // 同次數時遊戲取決於 Lua 表的走訪順序（未定義）；引擎取較高的牌型
            let mut counts = self.hand_type_counts;
            counts[8] += counts[9];
            counts[9] = 0;
            let order = [12usize, 11, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0];
            let mut best = 0usize;
            let mut best_n = -1;
            for &h in &order {
                if counts[h] > best_n {
                    best_n = counts[h];
                    best = h;
                }
            }
            self.ox_hand = best;
        }
        // boss_disabled 留到下一個 Blind 設定時才清：結算時的目標分數（停用後的 Wall ×2）要跟過關時一致
        self.boss_triggered = false;
        self.boss_prepped = false;
        self.boss_discards_sub = 0;
        self.boss_hands_sub = 0;
    }

    /// HSM-9: 為當前 Ante 抽選 Boss（Ante 開始時呼叫；只影響觀測，不啟用效果）
    /// 這個 Ante 的 Small / Big Blind 的 Tag（遊戲在 Ante 開始時就擲好，選 Blind 的畫面看得到）
    pub fn roll_ante_tags(&mut self) {
        self.boss_rerolled_this_ante = false;
        let a = super::tag_events::roll_tag(self);
        let b = super::tag_events::roll_tag(self);
        self.blind_tags = [Some(a), Some(b)];
    }

    pub fn roll_upcoming_boss(&mut self) {
        // 遊戲：Ante 為 8 的倍數時抽 Showdown Boss，其餘抽「最低 Ante ≤ 目前 Ante」的一般 Boss；
        // 只從「出現次數最少」的 Boss 中抽，所以全部出現過一次之前不會重複
        let ante = self.ante_num();
        let pool: Vec<BossBlind> = if ante >= 8 && ante % 8 == 0 {
            BossBlind::showdown_bosses().to_vec()
        } else {
            BossBlind::regular_bosses().iter().copied().filter(|b| b.min_ante() <= ante.max(1)).collect()
        };
        let fewest = pool.iter().map(|b| self.boss_appearances[b.to_int() as usize]).min().unwrap_or(0);
        let candidates: Vec<BossBlind> =
            pool.into_iter().filter(|b| self.boss_appearances[b.to_int() as usize] == fewest).collect();
        self.upcoming_boss = candidates.choose(&mut self.rng).copied();
        if let Some(b) = self.upcoming_boss {
            self.boss_appearances[b.to_int() as usize] += 1;
        }
    }

    /// 啟用本 Ante 的 Boss（進入 Boss Blind 時呼叫）；若尚未抽選則先抽選
    pub fn select_random_boss(&mut self) {
        if self.upcoming_boss.is_none() {
            self.roll_upcoming_boss();
        }
        self.boss_blind = self.upcoming_boss;
    }

    /// 觀測用 Boss：Boss Blind 中顯示啟用中的 Boss，其餘時間顯示本 Ante 即將到來的 Boss
    pub fn visible_boss(&self) -> Option<BossBlind> {
        if self.blind_type == Some(BlindType::Boss) && self.stage == Stage::Blind {
            self.boss_blind
        } else {
            self.boss_blind.or(self.upcoming_boss)
        }
    }

    /// 處理 Glass 牌破碎
    pub fn break_glass_cards(&mut self, selected_mask: u32, glass_indices: &[usize]) {
        if glass_indices.is_empty() {
            return;
        }

        let mut selected_idx = 0;
        let mut to_remove = Vec::new();

        for (hand_idx, _) in self.hand.iter().enumerate() {
            if ((selected_mask >> hand_idx) & 1) == 1 {
                if glass_indices.contains(&selected_idx) {
                    to_remove.push(hand_idx);
                }
                selected_idx += 1;
            }
        }

        to_remove.sort_unstable_by(|a, b| b.cmp(a));
        for idx in to_remove {
            self.hand.remove(idx);
        }
    }

    /// 處理棄牌（含 Purple Seal 效果）
    pub fn discard_with_seals(&mut self, mask: u32) -> i32 {
        let mut purple_count = 0;

        let mut new_hand = Vec::new();
        for (idx, card) in self.hand.iter().enumerate() {
            if ((mask >> idx) & 1) == 1 {
                if card.seal == Seal::Purple && !card.debuffed {
                    purple_count += 1;
                }
                let mut c = *card;
                c.face_down = false;
                c.forced = false;
                self.discarded.push(c);
            } else {
                let mut c = *card;
                c.forced = false; // 遊戲：棄牌時清除 Cerulean Bell 的強制選取，抽完牌再選一張
                new_hand.push(c);
            }
        }

        self.hand = new_hand;
        purple_count
    }

    /// 棄牌之後補牌（呼叫前要先把 discards_used_this_blind 加 1，The Serpent 才會生效）
    pub fn draw_after_discard(&mut self) {
        let n = self.draw_count_after_action(self.hand.len());
        self.draw_to_hand(n);
    }

    /// 計算 Steel 牌的 mult 加成
    #[allow(dead_code)]
    pub fn steel_mult_bonus(&self) -> f32 {
        let mut x_mult = 1.0;
        for card in &self.hand {
            if card.enhancement == Enhancement::Steel {
                x_mult *= 1.5;
            }
        }
        x_mult
    }

    /// 計算 Gold 牌的回合結束金幣
    pub fn gold_card_money(&self) -> i64 {
        self.hand
            .iter()
            .filter(|c| c.enhancement == Enhancement::Gold && !c.debuffed)
            .count() as i64
            * 3
    }

    /// 計算有效手牌大小（考慮 Joker 修正）
    /// - Juggler: +1
    /// 計算有效 Joker 槽位上限
    ///
    /// 考慮：
    /// - Voucher 效果 (Blank, Antimatter)
    /// - Negative edition 的 Joker 不佔槽位，等同於 +1 槽位
    pub fn effective_joker_slot_limit(&self) -> usize {
        let base = self.joker_slot_limit;
        let voucher_bonus = self.voucher_effects.joker_slot_bonus;
        let negative_count = self.jokers.iter().filter(|j| j.is_negative).count();
        // HSM-10: 觀測與 SELL 動作頭只有 JOKER_SLOTS 個槽位，超出者對 agent 不可見也無法賣出 → 硬上限
        // 形式驗證：game::rules::proofs::k3_joker_slots_bounded（原 `as usize` 對負 bonus 會 wrap）
        crate::game::rules::clamp_joker_slots(base, voucher_bonus, negative_count)
    }

    /// 計算有效手牌大小
    ///
    /// 考慮 Joker 效果:
    /// - Juggler: +1
    /// - Troubadour: +2
    /// - Stuntman: -2
    /// - TurtleBean: 由 JokerState::Counter 追蹤
    /// - TheManacle (Boss): -1
    /// - Purple Stake 及以上: -1
    pub fn effective_hand_size(&self) -> usize {
        let base = crate::game::BASE_HAND_SIZE as i32;
        let mut modifier: i32 = 0;

        for joker in &self.jokers {
            if !joker.is_active() {
                continue;
            }
            let delta = match joker.id {
                // 遊戲 add_to_deck 的手牌上限：Juggler +1、Troubadour +2、Merry Andy −1、Stuntman −2、Turtle Bean +剩餘值
                JokerId::Juggler => 1,
                JokerId::Troubadour => 2,
                JokerId::Merry => -1,
                JokerId::Stuntman => -2,
                JokerId::TurtleBean => joker.ab.n as i32,
                _ => 0,
            };
            modifier = modifier.saturating_add(delta);
        }

        // Boss Blind 效果
        if self.active_boss() == Some(BossBlind::TheManacle) {
            modifier = modifier.saturating_sub(1);
        }

        // Juggle Tag：這一回合 +3
        modifier = modifier.saturating_add(self.juggle_hand_size);

        // Paint Brush / Palette：手牌上限 +1
        modifier = modifier.saturating_add(self.voucher_effects.hand_size_bonus);

        // Spectral 永久效果 (Ouija, Ectoplasm)
        modifier = modifier.saturating_add(self.hand_size_modifier);

        // Purple Stake 及以上: -1 手牌大小
        modifier = modifier.saturating_add(self.stake.hand_size_modifier());

        // HSM-10: 觀測與選牌動作頭只有 HAND_SIZE 個位置，超出的手牌不可見也無法選取 → 硬上限
        // 形式驗證：game::rules::proofs::k2_hand_size_bounded
        crate::game::rules::clamp_hand_size(base, modifier)
    }

    /// HSM-10: 強制可觀測容量不變式（手牌 ≤ HAND_SIZE、Joker ≤ JOKER_SLOTS、消耗品 ≤ 容量）
    /// 超出的手牌放回牌庫頂（下次優先抽到），不會遺失
    pub fn enforce_observable_capacity(&mut self) {
        // 消耗品容量由牌組與 Voucher 決定：每步結束都重算，觀測與 is_full 不會看到上一步的舊值
        self.sync_consumable_capacity();
        while self.hand.len() > HAND_SIZE {
            if let Some(card) = self.hand.pop() {
                self.deck.push(card);
                self.capacity_clamps += 1;
            }
        }
        if self.jokers.len() > JOKER_SLOTS {
            self.jokers.truncate(JOKER_SLOTS);
            self.capacity_clamps += 1;
        }
        // 消耗品：總數不超過觀測格數（Negative 不佔「容量」，但佔觀測格）
        if self.consumables.items().len() > crate::game::CONSUMABLE_SLOT_COUNT {
            self.consumables.truncate(crate::game::CONSUMABLE_SLOT_COUNT);
            self.capacity_clamps += 1;
        }
        self.sanitize_selection_mask();
    }

    // =========================================================================
    // 卡牌操作系統 (Card Manipulation System)
    // =========================================================================

    /// 銷毀手牌中指定索引的卡牌
    ///
    /// 觸發 Joker 效果:
    /// - Canio/Caino: 銷毀人頭牌時 +X Mult
    ///
    /// 返回銷毀的人頭牌數量（用於 Joker 狀態更新）
    pub fn destroy_cards_from_hand(&mut self, indices: &[usize]) -> i32 {
        if indices.is_empty() {
            return 0;
        }

        let mut face_cards_destroyed = 0;

        // 計算銷毀的人頭牌數量
        for &idx in indices {
            if idx < self.hand.len() {
                let card = &self.hand[idx];
                if card.is_face() {
                    face_cards_destroyed += 1;
                }
            }
        }

        // 從大到小排序，避免索引偏移問題
        let mut sorted_indices: Vec<usize> = indices.to_vec();
        sorted_indices.sort_unstable_by(|a, b| b.cmp(a));
        sorted_indices.dedup();

        // 移除卡牌
        let mut removed = Vec::new();
        for idx in sorted_indices {
            if idx < self.hand.len() {
                removed.push(self.hand.remove(idx));
            }
        }

        // Canio 對被摧毀的人頭牌反應（遊戲：消耗品毀牌時 Glass 還沒碎，Glass Joker 不在這裡算）
        super::joker_events::cards_removed(self, &removed, 0);

        face_cards_destroyed
    }

    /// 將新卡牌加入牌組
    ///
    /// 觸發 Joker 效果:
    /// - Hologram: 每加入一張牌 +0.25 X Mult
    ///
    /// 返回實際加入的卡牌數量
    /// 新牌放進手牌（遊戲 G.hand:emplace，例如 Cryptid、Familiar）。
    /// 觀測只有 HAND_SIZE 格：手牌已滿時改放進牌組最上面（下一張抽到）。通知 Hologram。
    pub fn add_cards_to_hand(&mut self, cards: Vec<Card>) -> usize {
        let count = cards.len();
        for mut c in cards {
            c.face_down = false;
            c.forced = false;
            if self.hand.len() < HAND_SIZE {
                c.debuffed = self.boss_debuffs_card(&c);
                self.hand.push(c);
            } else {
                self.deck.push(c);
            }
        }
        super::joker_events::playing_cards_added(self, count);
        count
    }

    /// 遊戲 poll_edition（保證有版本、沒有 Negative）：Foil 50%、Holographic 35%、Polychrome 15%
    pub fn roll_guaranteed_edition(&mut self) -> crate::game::Edition {
        let r: f64 = self.rng.gen();
        if r > 0.85 {
            crate::game::Edition::Polychrome
        } else if r > 0.5 {
            crate::game::Edition::Holographic
        } else {
            crate::game::Edition::Foil
        }
    }

    pub fn add_cards_to_deck(&mut self, cards: Vec<Card>) -> usize {
        let count = cards.len();

        // 加入牌組
        self.deck.extend(cards);

        super::joker_events::playing_cards_added(self, count);

        count
    }

    /// 增強手牌中指定索引的卡牌
    ///
    /// 用於 Tarot 卡效果:
    /// - The Magician (Lucky), The Empress (Mult), The Hierophant (Bonus)
    /// - The Lovers (Wild), The Chariot (Steel), Justice (Glass)
    /// - The Tower (Stone), The Devil (Gold)
    pub fn enhance_cards(&mut self, indices: &[usize], enhancement: Enhancement) {
        for &idx in indices {
            if idx < self.hand.len() {
                self.hand[idx].enhancement = enhancement;
            }
        }
    }

    /// 為手牌中指定索引的卡牌添加封印
    ///
    /// 用於 Spectral 卡效果:
    /// - Deja Vu (Red), Trance (Blue), Medium (Purple), Talisman (Gold)
    pub fn add_seals_to_cards(&mut self, indices: &[usize], seal: Seal) {
        for &idx in indices {
            if idx < self.hand.len() {
                self.hand[idx].seal = seal;
            }
        }
    }

    /// 轉換手牌中指定索引卡牌的花色
    ///
    /// 用於 Tarot 卡效果:
    /// - The World (Spades), The Star (Diamonds)
    /// - The Moon (Clubs), The Sun (Hearts)
    pub fn change_card_suits(&mut self, indices: &[usize], suit: u8) {
        for &idx in indices {
            if idx < self.hand.len() {
                self.hand[idx].suit = suit;
            }
        }
    }

    /// 轉換所有手牌為同一花色
    ///
    /// 用於 Spectral - Sigil
    pub fn convert_all_hand_to_suit(&mut self, suit: u8) {
        for card in &mut self.hand {
            card.suit = suit;
        }
    }

    /// 轉換所有手牌為同一點數
    ///
    /// 用於 Spectral - Ouija（會 -1 手牌大小）
    pub fn convert_all_hand_to_rank(&mut self, rank: u8) {
        for card in &mut self.hand {
            card.rank = rank;
        }
        // 注意：Ouija 的 -1 手牌大小效果應在調用處處理
        // self.hand_size_modifier -= 1;
    }

    /// Familiar / Grim / Incantation（遊戲 remove_card + extra）：
    /// 隨機摧毀 1 張手牌，再把 `ranks` 中隨機點數、隨機花色、隨機強化（不含 Stone）的新牌放進手牌
    pub fn destroy_one_and_create(&mut self, ranks: &[u8], count: usize) {
        if self.hand.is_empty() {
            return;
        }
        let victim = self.rng.gen_range(0..self.hand.len());
        self.destroy_cards_from_hand(&[victim]);
        const ENH: [Enhancement; 7] = [
            Enhancement::Bonus,
            Enhancement::Mult,
            Enhancement::Wild,
            Enhancement::Glass,
            Enhancement::Steel,
            Enhancement::Gold,
            Enhancement::Lucky,
        ];
        let mut new_cards = Vec::with_capacity(count);
        for _ in 0..count {
            let rank = ranks[self.rng.gen_range(0..ranks.len())];
            let suit = self.rng.gen_range(0..4u8);
            let mut c = Card::new(rank, suit);
            c.enhancement = ENH[self.rng.gen_range(0..ENH.len())];
            new_cards.push(c);
        }
        self.add_cards_to_hand(new_cards);
    }

    /// Immolate：隨機摧毀 5 張手牌，+$20
    pub fn immolate_effect(&mut self) {
        let mut pool: Vec<usize> = (0..self.hand.len()).collect();
        pool.shuffle(&mut self.rng);
        pool.truncate(5);
        self.destroy_cards_from_hand(&pool);
        self.money += 20;
    }

    // ========================================================================
    // Joker 助手方法
    // ========================================================================

    /// 檢查是否擁有指定 ID 的啟用 Joker
    pub fn has_joker(&self, id: JokerId) -> bool {
        self.jokers.iter().any(|j| j.is_active() && j.id == id)
    }

    /// 更新所有指定 ID 的啟用 Joker
    /// 加入一張 Joker（做遊戲建立時的設定：To Do List 抽牌型、Loyalty Card 記下出牌數）
    pub fn add_joker(&mut self, j: JokerSlot) {
        self.jokers.push(j);
        super::joker_events::init_new_jokers(self);
    }

    pub fn update_jokers(&mut self, id: JokerId, mut f: impl FnMut(&mut JokerSlot)) {
        for joker in &mut self.jokers {
            if joker.is_active() && joker.id == id {
                f(joker);
            }
        }
    }

    /// 更新第一個指定 ID 的啟用 Joker
    pub fn update_first_joker(&mut self, id: JokerId, f: impl FnOnce(&mut JokerSlot)) {
        if let Some(joker) = self.jokers.iter_mut().find(|j| j.is_active() && j.id == id) {
            f(joker);
        }
    }

    /// CreditCard: 計算負債限制（有 CreditCard 時 $20，否則 $0）
    pub fn debt_limit(&self) -> i64 {
        if self.has_joker(JokerId::CreditCard) { 20 } else { 0 }
    }

    /// 檢查是否負擔得起指定費用（考慮 CreditCard 負債）
    pub fn can_afford(&self, cost: i64) -> bool {
        cost <= self.money + self.debt_limit()
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_seed_uses_entropy() {
        let mut s1 = EnvState::new(0);
        let mut s2 = EnvState::new(0);
        s1.deal();
        s2.deal();
        let h1: Vec<(u8, u8)> = s1.hand.iter().map(|c| (c.rank, c.suit)).collect();
        let h2: Vec<(u8, u8)> = s2.hand.iter().map(|c| (c.rank, c.suit)).collect();
        assert_ne!(h1, h2, "seed=0 should randomize deals across episodes");
    }

    #[test]
    fn test_nonzero_seed_is_deterministic() {
        let mut s1 = EnvState::new(42);
        let mut s2 = EnvState::new(42);
        s1.deal();
        s2.deal();
        let h1: Vec<(u8, u8)> = s1.hand.iter().map(|c| (c.rank, c.suit)).collect();
        let h2: Vec<(u8, u8)> = s2.hand.iter().map(|c| (c.rank, c.suit)).collect();
        assert_eq!(h1, h2, "non-zero seed must remain deterministic");
    }
}

/// 擲一張 Joker 的貼紙；回傳是否為 Rental（呼叫端把售價設為 $1）
/// 卡包裡的一張牌
#[derive(Clone, Debug)]
pub enum PackCard {
    Consumable(Consumable),
    Joker(JokerSlot),
    Playing(Card),
}

/// 消耗品種類（產生用）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsumableKind {
    Tarot,
    Planet,
    Spectral,
}

pub fn roll_stickers(rng: &mut StdRng, stake: Stake, joker: &mut JokerSlot) -> bool {
    use crate::game::joker_rarity::{eternal_compat, perishable_compat};
    let poll: f64 = rng.gen();
    if stake.has_eternal_jokers() && poll > 0.7 {
        if eternal_compat(joker.id).unwrap_or(true) {
            joker.is_eternal = true;
        }
    } else if stake.has_perishable_jokers() && poll > 0.4 && poll <= 0.7 && perishable_compat(joker.id).unwrap_or(true) {
        joker.is_perishable = true;
        joker.perishable_rounds = 5;
    }
    if stake.has_rental_jokers() {
        let r: f64 = rng.gen();
        if r > 0.7 {
            joker.is_rental = true;
            return true;
        }
    }
    false
}
