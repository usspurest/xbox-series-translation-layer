//! Translates shader containers and says what came of each:
//! `cargo run -p victory-shader --example translate_one -- <file.cdxil>... [--out <folder>]`.
//! (`VICTORY_WAVE_WHY=1` has the translator say which form a wave64 program took.)
fn main() {
    // (As the runtime sets it from the device; `VICTORY_HOST_WAVE=32` for a card of 32-lane waves.)
    if let Some(n) = std::env::var("VICTORY_HOST_WAVE").ok().and_then(|v| v.parse().ok()) {
        victory_shader::emit::set_host_max_wave(n);
    }
    let mut out = None;
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--out" {
            out = args.next();
        } else {
            files.push(a);
        }
    }
    for path in files {
        let data = std::fs::read(&path).unwrap();
        let name = std::path::Path::new(&path)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        match victory_shader::emit::translate(&data) {
            Ok(t) => {
                let words: Vec<String> = t
                    .user_data
                    .iter()
                    .map(|u| format!("{:?}@{}", u.root, u.index))
                    .collect();
                println!(
                    "{name}: {} bytes of DXIL; user data {}",
                    t.dxil.len(),
                    words.join(" ")
                );
                if let Some(out) = &out {
                    std::fs::create_dir_all(out).unwrap();
                    std::fs::write(
                        std::path::Path::new(out).join(format!("{name}.dxil")),
                        &t.dxil,
                    )
                    .unwrap();
                }
            }
            Err(e) => println!("{name}: NO TRANSLATION: {e}"),
        }
    }
}
