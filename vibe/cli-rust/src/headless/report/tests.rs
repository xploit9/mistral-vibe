use serde_json::json;

use super::journal_approvals;
use crate::run_export::ApprovalPolicy;

#[test]
fn bypass_wins_over_policy_name() {
    let bypass = journal_approvals(&json!([]), "turn-1", Some("accept-edits"), true).unwrap();
    assert_eq!(bypass.policy_at_snapshot, ApprovalPolicy::Bypass);

    let policy = journal_approvals(&json!([]), "turn-1", Some("accept-edits"), false).unwrap();
    assert_eq!(policy.policy_at_snapshot, ApprovalPolicy::AcceptEdits);
}
