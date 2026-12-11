//! Blind 和 Boss Blind 定義


/// 遊戲階段
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    PreBlind,
    Blind,
    PostBlind,
    Shop,
    End(GameEnd),
}

/// 遊戲結束狀態
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameEnd {
    Win,
    Lose,
}

/// Blind 類型
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlindType {
    Small,
    Big,
    Boss,
}

impl BlindType {
    pub fn reward(&self) -> i64 {
        match self {
            BlindType::Small => 3,
            BlindType::Big => 4,
            BlindType::Boss => 5,
        }
    }

    /// 過關現金：Showdown Boss 給 $8（遊戲），其餘同 reward()
    pub fn reward_for(&self, boss: Option<BossBlind>) -> i64 {
        match (self, boss) {
            (BlindType::Boss, Some(b)) if b.is_showdown() => 8,
            _ => self.reward(),
        }
    }

    pub fn score_multiplier(&self) -> f32 {
        match self {
            BlindType::Small => 1.0,
            BlindType::Big => 1.5,
            BlindType::Boss => 2.0,
        }
    }

    pub fn next(&self) -> Option<BlindType> {
        match self {
            BlindType::Small => Some(BlindType::Big),
            BlindType::Big => Some(BlindType::Boss),
            BlindType::Boss => None, // Boss 之後進入下一個 Ante
        }
    }

    pub fn to_int(&self) -> i32 {
        match self {
            BlindType::Small => 0,
            BlindType::Big => 1,
            BlindType::Boss => 2,
        }
    }
}

/// Boss Blind 類型 - 每個有獨特的 debuff 效果
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BossBlind {
    // 一般 Boss（遊戲 1.0.1o 的 23 個；效果在 service 層依名稱實作）
    TheHook,     // 每次出牌時，從手牌隨機棄 2 張
    TheWall,     // 4 倍分數
    TheWheel,    // 抽到的牌 1/7 面朝下
    TheArm,      // 出牌時該牌型降 1 級（等級 > 1 時）
    TheFlint,    // 牌型的基礎 Chips 與 Mult 減半
    TheClub,     // 梅花被 debuff
    TheWindow,   // 方塊被 debuff
    TheHead,     // 紅心被 debuff
    TheGoad,     // 黑桃被 debuff
    ThePsychic,  // 必須出 5 張
    TheMouth,    // 這回合只能出一種牌型
    TheEye,      // 這回合不能重複牌型
    ThePlant,    // 人頭牌被 debuff
    TheSerpent,  // 出牌或棄牌後固定抽 3 張
    TheOx,       // 出「最常出的牌型」時金錢歸 0
    TheHouse,    // 第一手牌面朝下
    TheMark,     // 人頭牌抽到時面朝下
    TheFish,     // 出牌後抽到的牌面朝下
    TheManacle,  // 手牌上限 -1
    ThePillar,   // 本 Ante 打過的牌被 debuff
    TheNeedle,   // 只有 1 手
    TheWater,    // 開局 0 次棄牌
    // Showdown（Ante 8 的倍數）
    VioletVessel, // 6 倍分數
    Crimson,      // Crimson Heart：每手隨機 debuff 一張 Joker
    Cerulean,     // Cerulean Bell：每次抽牌強制選中一張
    Amber,        // Amber Acorn：Joker 翻面並洗亂順序
    Verdant,      // Verdant Leaf：所有牌被 debuff，賣出 Joker 後解除
    TheTooth,     // 每打出一張牌 -$1（放最後，保留舊 ID）
}

impl BossBlind {
    /// Boss Blind 的分數倍數；被停用（Chicot / Luchador / Verdant 賣 Joker）時 Wall 與 Violet Vessel 降為 2 倍
    pub fn score_multiplier(&self) -> f32 {
        match self {
            BossBlind::TheWall => 4.0,
            BossBlind::VioletVessel => 6.0,
            BossBlind::TheNeedle => 1.0, // 遊戲：The Needle 只有 1x（只能出 1 手）
            _ => 2.0,
        }
    }

    pub fn disabled_score_multiplier(&self) -> f32 {
        match self {
            BossBlind::TheWall => 2.0,       // 遊戲：停用時 chips / 2
            BossBlind::VioletVessel => 2.0,  // 遊戲：停用時 chips / 3
            _ => self.score_multiplier(),
        }
    }

    /// 轉換為整數 ID (用於 observation)。0–20 與舊版相同；21 原為自創的 TheHead，改為 The Water；27 = The Tooth
    pub fn to_int(&self) -> i32 {
        match self {
            BossBlind::TheHook => 0,
            BossBlind::TheWall => 1,
            BossBlind::TheWheel => 2,
            BossBlind::TheArm => 3,
            BossBlind::TheFlint => 4,
            BossBlind::TheClub => 5,
            BossBlind::TheWindow => 6,
            BossBlind::TheHead => 7,
            BossBlind::TheGoad => 8,
            BossBlind::ThePsychic => 9,
            BossBlind::TheMouth => 10,
            BossBlind::TheEye => 11,
            BossBlind::ThePlant => 12,
            BossBlind::TheSerpent => 13,
            BossBlind::TheOx => 14,
            BossBlind::TheHouse => 15,
            BossBlind::TheMark => 16,
            BossBlind::TheFish => 17,
            BossBlind::TheManacle => 18,
            BossBlind::ThePillar => 19,
            BossBlind::TheNeedle => 20,
            BossBlind::TheWater => 21,
            BossBlind::VioletVessel => 22,
            BossBlind::Crimson => 23,
            BossBlind::Cerulean => 24,
            BossBlind::Amber => 25,
            BossBlind::Verdant => 26,
            BossBlind::TheTooth => 27,
        }
    }

    /// 一般 Boss 列表（23 個）
    pub fn regular_bosses() -> &'static [BossBlind] {
        &[
            BossBlind::TheHook,
            BossBlind::TheWall,
            BossBlind::TheWheel,
            BossBlind::TheArm,
            BossBlind::TheFlint,
            BossBlind::TheClub,
            BossBlind::TheWindow,
            BossBlind::TheHead,
            BossBlind::TheGoad,
            BossBlind::ThePsychic,
            BossBlind::TheMouth,
            BossBlind::TheEye,
            BossBlind::ThePlant,
            BossBlind::TheSerpent,
            BossBlind::TheOx,
            BossBlind::TheHouse,
            BossBlind::TheMark,
            BossBlind::TheFish,
            BossBlind::TheManacle,
            BossBlind::ThePillar,
            BossBlind::TheNeedle,
            BossBlind::TheWater,
            BossBlind::TheTooth,
        ]
    }

    /// 遊戲中這個 Boss 最早出現的 Ante
    pub fn min_ante(&self) -> i32 {
        match self {
            BossBlind::TheHook | BossBlind::TheClub | BossBlind::ThePsychic | BossBlind::TheGoad
            | BossBlind::TheWindow | BossBlind::TheManacle | BossBlind::ThePillar | BossBlind::TheHead => 1,
            BossBlind::TheEye | BossBlind::TheTooth => 3,
            BossBlind::ThePlant => 4,
            BossBlind::TheSerpent => 5,
            BossBlind::TheOx => 6,
            BossBlind::VioletVessel | BossBlind::Crimson | BossBlind::Cerulean | BossBlind::Amber
            | BossBlind::Verdant => 8,
            _ => 2, // House, Wall, Wheel, Arm, Fish, Mouth, Needle, Flint, Mark, Water
        }
    }

    pub fn is_showdown(&self) -> bool {
        Self::showdown_bosses().contains(self)
    }

    pub fn showdown_bosses() -> &'static [BossBlind] {
        &[
            BossBlind::VioletVessel,
            BossBlind::Crimson,
            BossBlind::Cerulean,
            BossBlind::Amber,
            BossBlind::Verdant,
        ]
    }

    /// 這個 Boss debuff 的花色（0 = Spade, 1 = Diamond, 2 = Heart, 3 = Club）
    pub fn debuffed_suit(&self) -> Option<u8> {
        match self {
            BossBlind::TheGoad => Some(0),
            BossBlind::TheWindow => Some(1),
            BossBlind::TheHead => Some(2),
            BossBlind::TheClub => Some(3),
            _ => None,
        }
    }

    /// 只看原始花色（Wild / Smeared 由 service 層處理）
    pub fn disables_suit(&self, suit: u8) -> bool {
        self.debuffed_suit() == Some(suit)
    }

    /// 檢查是否禁用 Face Card
    pub fn disables_face_cards(&self) -> bool {
        matches!(self, BossBlind::ThePlant)
    }

    /// 檢查是否需要剛好 5 張牌
    pub fn requires_five_cards(&self) -> bool {
        matches!(self, BossBlind::ThePsychic)
    }

    /// 獲取最大出牌次數 (某些 Boss 會限制)
    pub fn max_plays(&self) -> Option<i32> {
        match self {
            BossBlind::TheNeedle => Some(1),
            _ => None,
        }
    }
}

pub const BOSS_BLIND_COUNT: usize = 28;

/// Ante 定義
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ante {
    One,
    Two,
    Three,
    Four,
    Five,
    Six,
    Seven,
    Eight,
}

impl Ante {
    pub fn base_score(&self) -> i64 {
        // 正確的 Balatro 基礎分數 (White Stake)
        match self {
            Ante::One => 300,
            Ante::Two => 800,
            Ante::Three => 2_000,
            Ante::Four => 5_000,
            Ante::Five => 11_000,
            Ante::Six => 20_000,
            Ante::Seven => 35_000,
            Ante::Eight => 50_000,
        }
    }

    pub fn next(&self) -> Option<Ante> {
        match self {
            Ante::One => Some(Ante::Two),
            Ante::Two => Some(Ante::Three),
            Ante::Three => Some(Ante::Four),
            Ante::Four => Some(Ante::Five),
            Ante::Five => Some(Ante::Six),
            Ante::Six => Some(Ante::Seven),
            Ante::Seven => Some(Ante::Eight),
            Ante::Eight => None,
        }
    }

    pub fn to_int(&self) -> i32 {
        match self {
            Ante::One => 1,
            Ante::Two => 2,
            Ante::Three => 3,
            Ante::Four => 4,
            Ante::Five => 5,
            Ante::Six => 6,
            Ante::Seven => 7,
            Ante::Eight => 8,
        }
    }
}

// ============================================================================
// 單元測試
// ============================================================================

/// Ante 的基礎 chips（遊戲：balatrowiki Blinds and Antes 表，含 Green / Purple Stake 的加速表）。
/// `scaling`：0 = White/Red，1 = Green/Black/Blue（Green 起），2 = Purple 起。
/// Ante ≤ 0 為 100；Ante 9 起為無盡公式（見 endless_base_chips）。回傳 f64：Ante 39 起超過 f64 上限 → inf。
pub fn ante_base_chips(ante: i32, scaling: u8) -> f64 {
    const TABLE: [[f64; 8]; 3] = [
        [300.0, 800.0, 2_000.0, 5_000.0, 11_000.0, 20_000.0, 35_000.0, 50_000.0],
        [300.0, 900.0, 2_600.0, 8_000.0, 20_000.0, 36_000.0, 60_000.0, 100_000.0],
        [300.0, 1_000.0, 3_200.0, 9_000.0, 25_000.0, 60_000.0, 110_000.0, 200_000.0],
    ];
    let row = &TABLE[(scaling as usize).min(2)];
    if ante < 1 {
        100.0
    } else if ante <= 8 {
        row[(ante - 1) as usize]
    } else {
        endless_base_chips(row[7], ante)
    }
}

/// 無盡模式（Ante 9 起）：ante8 × (1.6 + (0.75·k)^(1 + 0.2·k))^k，k = ante − 8，
/// 再「截斷」到兩位有效數字（例：Ante 9 = 115,400 → 110,000；Ante 12 ≈ 3.0e8）。
/// 超過 f64 上限時回傳 inf（遊戲顯示 naneinf，Ante 39）。
pub fn endless_base_chips(ante8: f64, ante: i32) -> f64 {
    let k = (ante - 8) as f64;
    let raw = ante8 * (1.6 + (0.75 * k).powf(1.0 + 0.2 * k)).powf(k);
    if !raw.is_finite() {
        return f64::INFINITY;
    }
    let digits = raw.log10().floor();
    let unit = 10f64.powf(digits - 1.0);
    (raw / unit).floor() * unit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_blind_type_basics() {
        assert_eq!(BlindType::Small.reward(), 3);
        assert_eq!(BlindType::Big.reward(), 4);
        assert_eq!(BlindType::Boss.reward(), 5);
        assert_eq!(BlindType::Small.score_multiplier(), 1.0);
        assert_eq!(BlindType::Boss.score_multiplier(), 2.0);
        assert_eq!(BlindType::Small.next(), Some(BlindType::Big));
        assert_eq!(BlindType::Big.next(), Some(BlindType::Boss));
        assert_eq!(BlindType::Boss.next(), None);
        assert_eq!(BlindType::Big.to_int(), 1);
    }

    #[test]
    fn test_boss_blind_rules() {
        assert_eq!(BossBlind::TheWall.score_multiplier(), 4.0);
        assert_eq!(BossBlind::VioletVessel.score_multiplier(), 6.0);
        assert_eq!(BossBlind::TheFlint.score_multiplier(), 2.0);

        assert!(BossBlind::ThePlant.disables_face_cards());
        assert!(!BossBlind::TheHook.disables_face_cards());

        assert!(BossBlind::ThePsychic.requires_five_cards());
        assert!(!BossBlind::TheNeedle.requires_five_cards());

        // Suit mapping: 0=Spade, 1=Diamond, 2=Heart, 3=Club
        assert_eq!(BossBlind::TheGoad.disables_suit(0), true);   // Spade=0
        assert_eq!(BossBlind::TheWindow.disables_suit(1), true); // Diamond=1
        assert_eq!(BossBlind::TheHead.disables_suit(2), true);   // Heart=2
        assert_eq!(BossBlind::TheClub.disables_suit(3), true);    // Club=3
        assert_eq!(BossBlind::TheGoad.disables_suit(2), false);
        assert_eq!(BossBlind::TheClub.disables_suit(0), false);   // Club != Spade
    }

    #[test]
    fn test_boss_blind_lists_and_limits() {
        assert_eq!(BossBlind::regular_bosses().len(), 23);
        assert_eq!(BossBlind::showdown_bosses().len(), 5);
        assert_eq!(BOSS_BLIND_COUNT, 28);

        assert_eq!(BossBlind::TheNeedle.max_plays(), Some(1));
        assert_eq!(BossBlind::Crimson.max_plays(), None);
        assert_eq!(BossBlind::TheHook.max_plays(), None);
    }

    #[test]
    fn test_ante_progression() {
        assert_eq!(Ante::One.base_score(), 300);
        assert_eq!(Ante::Five.base_score(), 11_000);
        assert_eq!(Ante::One.next(), Some(Ante::Two));
        assert_eq!(Ante::Seven.next(), Some(Ante::Eight));
        assert_eq!(Ante::Eight.next(), None);
        assert_eq!(Ante::Four.to_int(), 4);
    }
}
