//! Runs a container's compute program through the translator's stages one by one and says
//! where it stops: `cargo run -p victory-shader --example stages -- <file.cdxil>`.
use victory_shader::{Container, FourCC, HwStage};
fn main() {
    let path = std::env::args().nth(1).expect("a .cdxil file");
    let data = std::fs::read(&path).unwrap();
    let c = Container::parse(&data).unwrap();
    let dxil = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).unwrap();
    let mut native = victory_shader::native_programs(dxil.data)
        .unwrap()
        .into_iter()
        .find(|p| p.stage == HwStage::Cs)
        .unwrap();
    println!("layout: {:?}", native.layout);
    println!("used: {:?}", native.used);
    println!(
        "changed for the host: {}",
        victory_shader::emit::host_form(&c, &mut native)
    );
    println!(
        "count in: {:?}",
        victory_shader::counted::limit_sgpr(&native)
    );
    for i in victory_shader::gfx10::decode(&native.code)
        .unwrap()
        .iter()
        .take(12)
    {
        println!("{:6x}: {}", i.offset, i.text(native.wave64));
    }
    let p = match victory_shader::spill::build(&native) {
        Ok(p) => p,
        Err(e) => return println!("spill::build: {e}"),
    };
    println!("inputs: {:?}", p.inputs);
    let st = victory_shader::structure::structure(&p);
    println!(
        "structure: {}",
        if st.is_ok() {
            "ok".to_string()
        } else {
            format!("{:?}", st.as_ref().err())
        }
    );
    match victory_shader::resource::track(&p, &native.layout, native.stage, st.as_ref().ok()) {
        Ok(_) => println!("resource::track ok"),
        Err(e) => println!("resource::track: {e}"),
    }
    match victory_shader::io::raise(&p, &native) {
        Ok(_) => println!("io::raise ok"),
        Err(e) => println!("io::raise: {e}"),
    }
}
