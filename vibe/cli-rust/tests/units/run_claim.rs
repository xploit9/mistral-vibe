//! Headless claim admission and status correlation.

use std::fs;
use std::io::ErrorKind;
use std::sync::Barrier;
use std::thread;

use serde_json::json;
use vibe_rs::run_export::{claim_run, read_run_status, RunId, EXPORT_FILENAME, RUN_CLAIM_FILENAME};

#[test]
fn claim_and_status() {
    for invalid in ["", ".run", "-run", "_run", "a/b", "a\\b", "a b", "a\u{e9}"] {
        assert!(invalid.parse::<RunId>().is_err());
    }
    assert!("A".parse::<RunId>().is_ok());
    assert!("a".repeat(128).parse::<RunId>().is_ok());
    assert!("a".repeat(129).parse::<RunId>().is_err());

    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("nested/run");
    let first_id = "Run.1_A".parse::<RunId>().unwrap();
    let second_id = "Run-2".parse::<RunId>().unwrap();
    let ready = Barrier::new(2);
    let attempt = |id: &RunId| {
        ready.wait();
        claim_run(&output, id)
    };
    let attempts = thread::scope(|scope| {
        let first = scope.spawn(|| attempt(&first_id));
        let second = scope.spawn(|| attempt(&second_id));
        [first.join().unwrap(), second.join().unwrap()]
    });
    let winner = match attempts {
        [Ok(()), Err(error)] if error.kind() == ErrorKind::AlreadyExists => first_id,
        [Err(error), Ok(())] if error.kind() == ErrorKind::AlreadyExists => second_id,
        results => panic!("expected one admitted run and one conflict, got {results:?}"),
    };
    let status = || serde_json::to_value(read_run_status(&output).unwrap()).unwrap();
    assert_eq!(
        status(),
        json!({"schema_version": 1, "run_id": winner.as_str(), "state": "unsettled"})
    );

    let export_path = output.join(EXPORT_FILENAME);
    let mut export = json!({
        "schema_version": 1,
        "run_id": winner.as_str().to_ascii_lowercase(),
        "outcome": "deadline",
        "exit_code": 3,
        "session_id": "session-from-export",
        "extra": {"ignored": true}
    });
    let write_export = |export: &serde_json::Value| {
        fs::write(&export_path, serde_json::to_vec(export).unwrap()).unwrap();
    };
    let assert_invalid = || {
        assert_eq!(
            read_run_status(&output).unwrap_err().kind(),
            ErrorKind::InvalidData
        );
    };
    write_export(&export);
    assert_invalid();

    export["run_id"] = json!(winner.as_str());
    write_export(&export);
    assert_eq!(
        status(),
        json!({
            "schema_version": 1,
            "run_id": winner.as_str(),
            "state": "settled",
            "outcome": "deadline",
            "exit_code": 3,
            "session_id": "session-from-export"
        })
    );

    export["exit_code"] = json!(0);
    write_export(&export);
    assert_invalid();
    export["exit_code"] = json!(3);
    export["outcome"] = json!("sensitive data");
    write_export(&export);
    assert_invalid();
    assert!(!read_run_status(&output)
        .unwrap_err()
        .to_string()
        .contains("sensitive"));
    fs::write(&export_path, b"{truncated").unwrap();
    assert_invalid();
    fs::write(
        &export_path,
        json!([1, winner.as_str(), "deadline", 3, null]).to_string(),
    )
    .unwrap();
    assert_invalid();
    fs::remove_file(&export_path).unwrap();

    let claim_path = output.join(RUN_CLAIM_FILENAME);
    let claim = fs::read_to_string(&claim_path).unwrap();
    fs::write(&claim_path, format!("{claim}{}", " ".repeat(1024))).unwrap();
    assert_invalid();
    fs::write(&claim_path, json!([1, winner.as_str()]).to_string()).unwrap();
    assert_invalid();
    fs::write(&claim_path, claim).unwrap();

    let legacy_output = root.path().join("legacy");
    fs::create_dir(&legacy_output).unwrap();
    fs::write(legacy_output.join(EXPORT_FILENAME), b"existing export").unwrap();
    assert_eq!(
        claim_run(&legacy_output, &winner).unwrap_err().kind(),
        ErrorKind::AlreadyExists
    );
    assert!(!legacy_output.join(RUN_CLAIM_FILENAME).exists());
    assert_eq!(
        read_run_status(&legacy_output).unwrap_err().kind(),
        ErrorKind::NotFound
    );

    #[cfg(unix)]
    {
        let symlink_output = root.path().join("symlink");
        fs::create_dir(&symlink_output).unwrap();
        let symlink = symlink_output.join(EXPORT_FILENAME);
        std::os::unix::fs::symlink(symlink_output.join("missing"), &symlink).unwrap();
        assert_eq!(
            claim_run(&symlink_output, &winner).unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        std::os::unix::fs::symlink(&symlink, &export_path).unwrap();
        assert_invalid();
    }
}

#[test]
fn a_dead_or_reused_claim_process_is_abandoned() {
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("run");
    let id = "worker".parse::<RunId>().unwrap();
    claim_run(&output, &id).unwrap();

    let claim_path = output.join(RUN_CLAIM_FILENAME);
    let original = fs::read_to_string(&claim_path).unwrap();
    let mut claim: serde_json::Value = serde_json::from_str(&original).unwrap();
    assert_eq!(claim["pid"], json!(std::process::id()));
    assert!(claim["process_start_time"].as_u64().is_some());
    let status = || serde_json::to_value(read_run_status(&output).unwrap()).unwrap();
    assert_eq!(status()["state"], json!("unsettled"));

    claim["pid"] = json!(u32::MAX);
    fs::write(&claim_path, serde_json::to_vec(&claim).unwrap()).unwrap();
    assert_eq!(status()["state"], json!("abandoned"));

    claim["pid"] = json!(std::process::id());
    claim["process_start_time"] = json!(claim["process_start_time"].as_u64().unwrap() + 1);
    fs::write(&claim_path, serde_json::to_vec(&claim).unwrap()).unwrap();
    assert_eq!(status()["state"], json!("abandoned"));

    fs::write(
        &claim_path,
        json!({"schema_version": 1, "run_id": id.as_str()}).to_string(),
    )
    .unwrap();
    assert_eq!(status()["state"], json!("unsettled"));

    fs::write(&claim_path, original).unwrap();
    claim.as_object_mut().unwrap().remove("process_start_time");
    fs::write(&claim_path, serde_json::to_vec(&claim).unwrap()).unwrap();
    assert_eq!(
        read_run_status(&output).unwrap_err().kind(),
        ErrorKind::InvalidData
    );
}

#[cfg(unix)]
#[test]
fn shared_bounded_reader_keeps_the_callers_symlink_behavior() {
    use vibe_rs::utils::local_file::read_regular;

    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("target");
    let link = root.path().join("link");
    fs::write(&target, b"{}").unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();

    assert_eq!(
        read_regular(&link, 2, false).unwrap_err().kind(),
        ErrorKind::InvalidData
    );
    assert_eq!(read_regular(&link, 2, true).unwrap(), b"{}");
    assert_eq!(
        read_regular(&link, 1, true).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}
