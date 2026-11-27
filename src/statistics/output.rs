use std::time::Instant;
use std::fs::OpenOptions;
use std::io::Write;
use crate::utils::config::config;

pub fn handle_output(
    iter: u32,
    start: &Instant,
    temperature: f32,
    charge: f32,
    mag:[f64;3],
    neel:[f64;3],
    waveform_fraction: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut file = OpenOptions::new().create(true).append(true).open(
        config().output_file.clone()
    )?;

    let formatted_output = format!(
        "{}: {:.3?} \tQ: {:.3} \tMag: {:.5} {:.5} {:.5} \tNeel: {:.5} {:.5} {:.5} \tTemp: {:.3} \tWave:{:.3}",
       iter, start.elapsed(), charge,
       mag[0], mag[1], mag[2], neel[0], neel[1], neel[2], temperature, config().waveform.sample(waveform_fraction),);
    println!("{}", formatted_output);
    writeln!(file, "{}", formatted_output).expect("Failed to write to output file");
    Ok(())
}
