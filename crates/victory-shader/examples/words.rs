//! Prints each instruction of a container's native programs with its machine words:
//! `cargo run -p victory-shader --example words -- <file.cdxil>`.
fn main() {
    let path = std::env::args().nth(1).expect("a .cdxil file");
    let data = std::fs::read(&path).unwrap();
    let container = victory_shader::Container::parse(&data).unwrap();
    for part in &container.parts {
        let Ok(programs) = victory_shader::native_programs(part.data) else {
            continue;
        };
        for p in programs {
            let insts = victory_shader::gfx10::decode(&p.code).unwrap();
            for (n, i) in insts.iter().enumerate() {
                let end = insts.get(n + 1).map_or(p.code.len(), |next| next.offset);
                let words: Vec<String> = p.code[i.offset..end]
                    .chunks_exact(4)
                    .map(|w| format!("{:08x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
                    .collect();
                println!(
                    "{:6x}: {:30} {}",
                    i.offset,
                    words.join(" "),
                    i.text(p.wave64)
                );
            }
        }
    }
}
