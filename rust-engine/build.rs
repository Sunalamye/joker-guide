fn main() {
    // 沒有設定 PROTOC 時使用內建的 protoc（protoc-bin-vendored），使用者與 CI 都不必另外安裝 protobuf-compiler
    if std::env::var_os("PROTOC").is_none() {
        let protoc = protoc_bin_vendored::protoc_bin_path().expect("no vendored protoc for this platform; set PROTOC");
        std::env::set_var("PROTOC", protoc);
    }
    println!("cargo:rerun-if-changed=../proto/joker_guide.proto");
    tonic_build::configure()
        .build_server(true)
        .build_client(false)
        .compile(&["../proto/joker_guide.proto"], &["../proto"])
        .expect("failed to compile proto");
}
