//! Required receipt matching, input validation, and serialized check statuses.

use serde_json::{json, to_value};
use vibe_rs::run_export::{
    evaluate_verification, validate_verification_requirements, VerificationCheck,
    VerificationFreshness, VerificationReceipt, VerificationRequirement,
};

#[test]
fn verification_policy() {
    let digest = "0123456789abcdef".repeat(4);
    let other_digest = "b".repeat(64);
    let requirement = |gate_id: &str| {
        format!("{gate_id}@{digest}")
            .parse::<VerificationRequirement>()
            .unwrap()
    };
    let receipt = |gate_id: &str| VerificationReceipt {
        gate_id: gate_id.to_owned(),
        exit_status: Some(0),
        command_definition_digest: digest.clone(),
        checked_tree_fingerprint: "c".repeat(64),
        checked_at: "2026-12-03T00:00:00Z".to_owned(),
        freshness: VerificationFreshness::Matches,
    };
    let receipts = [
        receipt("duplicate"),
        VerificationReceipt {
            exit_status: Some(3),
            ..receipt("failed")
        },
        VerificationReceipt {
            freshness: VerificationFreshness::Stale,
            ..receipt("stale")
        },
        receipt("check:G_1.test-2"),
        VerificationReceipt {
            command_definition_digest: other_digest.clone(),
            ..receipt("different-definition")
        },
        VerificationReceipt {
            command_definition_digest: other_digest.clone(),
            ..receipt("duplicate")
        },
        VerificationReceipt {
            exit_status: None,
            ..receipt("no-exit-status")
        },
        VerificationReceipt {
            freshness: VerificationFreshness::Unknown,
            ..receipt("unknown-tree")
        },
        receipt("unrequested"),
    ];
    let cases = [
        ("missing", "missing"),
        ("check:G_1.test-2", "passed"),
        ("different-definition", "definition_mismatch"),
        ("duplicate", "duplicate"),
        ("unknown-tree", "unknown_tree"),
        ("stale", "stale"),
        ("failed", "unsuccessful"),
        ("no-exit-status", "unsuccessful"),
    ];
    let requirements = cases.map(|(gate_id, _)| requirement(gate_id));
    assert_eq!(validate_verification_requirements(&requirements), Ok(()));
    let checks = evaluate_verification(&requirements, Some(&receipts));
    assert_eq!(checks.len(), cases.len());
    for (check, (gate_id, status)) in checks.iter().zip(cases) {
        assert_eq!(check.passed(), status == "passed");
        let value = to_value(check).unwrap();
        assert_eq!(value, json!({"gate_id": gate_id, "status": status}));
        assert_eq!(
            serde_json::from_value::<VerificationCheck>(value).unwrap(),
            *check
        );
    }

    let unavailable = evaluate_verification(&requirements[..1], None);
    assert_eq!(
        to_value(&unavailable).unwrap(),
        json!([{"gate_id": "missing", "status": "receipts_unavailable"}]),
    );
    assert!(!unavailable[0].passed());
    assert!(evaluate_verification(&[], None).is_empty());

    for invalid in [
        "gate".to_owned(),
        format!("@{digest}"),
        format!(".gate@{digest}"),
        format!("bad/gate@{digest}"),
        format!("{}@{digest}", "a".repeat(129)),
        format!("gate@{}", &digest[..63]),
        format!("gate@{digest}0"),
        format!("gate@{}", digest.to_ascii_uppercase()),
        format!("gate@{}g", &digest[..63]),
        format!("gate@@{digest}"),
    ] {
        assert!(
            invalid.parse::<VerificationRequirement>().is_err(),
            "{invalid}"
        );
    }

    let max_id = "a".repeat(128);
    assert_eq!(requirement(&max_id).gate_id(), max_id);
    let duplicate = format!("check:G_1.test-2@{other_digest}").parse().unwrap();
    assert!(validate_verification_requirements(&[requirements[1].clone(), duplicate]).is_err());
    let at_and_over_limit: Vec<_> = (0..=128)
        .map(|i| requirement(&format!("gate:{i}")))
        .collect();
    assert_eq!(
        validate_verification_requirements(&at_and_over_limit[..128]),
        Ok(())
    );
    assert!(validate_verification_requirements(&at_and_over_limit).is_err());
}
