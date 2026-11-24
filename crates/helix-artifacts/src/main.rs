use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut arguments = std::env::args_os().skip(1);
    let directory = match (arguments.next(), arguments.next()) {
        (Some(directory), None) => directory,
        _ => {
            let _ = writeln!(io::stderr().lock(), "Usage: helix-inspect RUN_DIRECTORY");
            return ExitCode::from(2);
        }
    };
    let report = helix_artifacts::inspect_run(Path::new(&directory));
    let mut stdout = io::stdout().lock();
    let written = serde_json::to_writer(&mut stdout, &report)
        .map_err(io::Error::other)
        .and_then(|()| stdout.write_all(b"\n"))
        .and_then(|()| stdout.flush());
    if let Err(error) = written {
        let _ = writeln!(
            io::stderr().lock(),
            "Cannot write inspection report: {error}"
        );
        return ExitCode::from(2);
    }
    if report["integrity"] == "complete" && report["recorded_status"] == "succeeded" {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
