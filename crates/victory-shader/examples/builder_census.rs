//! Lists the structure builder's programs among the shader containers of a
//! folder (the compute programs that read their root parameters from a
//! spilled user-data table), and for each what decides whether its lanes
//! past a dispatch's count of threads are kept from running on this host:
//! `cargo run --release -p victory-shader --example builder_census -- <folder of .cdxil>`.
use victory_shader::emit::USER_DISPATCH_THREADS_X;
use victory_shader::native::RootType;
use victory_shader::native::StageIo;

fn main() {
    let folder = std::env::args().nth(1).expect("a folder of .cdxil files");
    let mut rows = Vec::new();
    for entry in std::fs::read_dir(&folder).unwrap().flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "cdxil") {
            continue;
        }
        let Ok(data) = std::fs::read(&path) else {
            continue;
        };
        let Ok(container) = victory_shader::Container::parse(&data) else {
            continue;
        };
        for part in &container.parts {
            let Ok(programs) = victory_shader::native_programs(part.data) else {
                continue;
            };
            for p in programs {
                let StageIo::Cs(cs) = &p.io else { continue };
                if !victory_shader::spill::is_spilled(&p) {
                    continue;
                }
                let Ok(code) = victory_shader::gfx10::decode(&p.code) else {
                    continue;
                };
                let text: Vec<String> = code.iter().map(|i| i.text(p.wave64)).collect();
                let has = |what: &str| text.iter().filter(|t| t.contains(what)).count();
                let translated = victory_shader::emit::translate(&data);
                let counted = match &translated {
                    Ok(t) => {
                        if t.user_data
                            .iter()
                            .any(|u| u.root == RootType::Other(USER_DISPATCH_THREADS_X))
                        {
                            "counted"
                        } else {
                            "NOT counted"
                        }
                    }
                    Err(_) => "no translation",
                };
                rows.push(format!(
                    "{} wave64={} threads={:?} insts={} barrier={} bcnt={} ff1={} readlane={} atomic={} store={} bvh={}: {}",
                    path.file_name().unwrap().to_string_lossy().split('.').next().unwrap_or(""),
                    u8::from(p.wave64),
                    cs.threads,
                    text.len(),
                    has("s_barrier"),
                    has("s_bcnt1"),
                    has("s_ff1"),
                    has("readlane") + has("readfirstlane"),
                    has("atomic"),
                    has("buffer_store") + has("global_store"),
                    has("bvh"),
                    counted,
                ));
            }
        }
    }
    rows.sort();
    for r in &rows {
        println!("{r}");
    }
    println!("{} programs", rows.len());
}
