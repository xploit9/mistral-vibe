//! Exercise receipt import against a live temporary Git tree.

use serde_json::json;

use super::*;

#[test]
fn fresh_stale_and_unknown_claims_keep_their_reported_exit_status() {
    let temp = tempfile::tempdir().unwrap();
    let workspace = temp.path().join("repo");
    fs::create_dir(&workspace).unwrap();
    git(&workspace, &["-c", "init.templateDir=", "init"]).unwrap();
    fs::write(workspace.join("tracked"), "initial").unwrap();
    git(&workspace, &["add", "--", "tracked"]).unwrap();

    let receipts = temp.path().join("receipts.json");
    let tree = verification_tree_fingerprint(&workspace).unwrap();
    let claims: Vec<_> = [Some(0), Some(13), None]
        .iter()
        .enumerate()
        .map(|(index, status)| {
            json!({
                "gate_id": format!("test:G{index}"),
                "exit_status": status,
                "command_definition_digest": "1".repeat(64),
                "checked_tree_fingerprint": tree,
                "checked_at": "2026-12-03T00:00:00Z",
            })
        })
        .collect();
    fs::write(&receipts, serde_json::to_vec(&claims).unwrap()).unwrap();

    let read = |cwd| read_verification_receipts(&receipts, cwd).unwrap();
    let claim_states = |cwd| {
        read(cwd)
            .into_iter()
            .map(|receipt| (receipt.freshness, receipt.exit_status))
            .collect::<Vec<_>>()
    };
    let expected = |freshness| {
        [
            (freshness, Some(0)),
            (freshness, Some(13)),
            (freshness, None),
        ]
    };
    assert_eq!(
        claim_states(Some(&workspace)),
        expected(VerificationFreshness::Matches)
    );

    fs::write(workspace.join("tracked"), "changed").unwrap();
    assert_eq!(
        claim_states(Some(&workspace)),
        expected(VerificationFreshness::Stale)
    );
    fs::write(workspace.join("tracked"), "initial").unwrap();
    fs::write(workspace.join("untracked"), "new").unwrap();
    assert_eq!(
        claim_states(Some(&workspace)),
        expected(VerificationFreshness::Stale)
    );
    fs::remove_file(workspace.join("untracked")).unwrap();
    fs::remove_file(workspace.join("tracked")).unwrap();
    assert_eq!(
        claim_states(Some(&workspace)),
        expected(VerificationFreshness::Stale)
    );
    assert_eq!(claim_states(None), expected(VerificationFreshness::Unknown));

    let mut invalid = claims[0].clone();
    invalid["command"] = json!("sensitive arguments");
    fs::write(&receipts, serde_json::to_vec(&[invalid]).unwrap()).unwrap();
    let err = read_verification_receipts(&receipts, None).unwrap_err();
    assert_eq!(err.to_string(), "invalid verification receipt JSON");

    let mut missing_exit = claims[0].clone();
    missing_exit.as_object_mut().unwrap().remove("exit_status");
    fs::write(&receipts, serde_json::to_vec(&[missing_exit]).unwrap()).unwrap();
    assert!(read_verification_receipts(&receipts, None).is_err());
}
