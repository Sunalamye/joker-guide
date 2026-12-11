pub mod proto {
    tonic::include_proto!("joker_guide.v1");
}

pub mod game;
pub mod reward;
pub mod service;

/// 引擎規則版本：每次改變遊戲規則（分數、效果、機率…）就提升。寫進每個 checkpoint 與結果檔，
/// 不同版本的結果不可比較。見 docs/AUDIT_FULL.md。
pub const ENGINE_VERSION: &str = "0.2.0-audit.8";
