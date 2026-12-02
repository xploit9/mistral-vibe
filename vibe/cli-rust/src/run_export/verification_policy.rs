//! Match required gates to the final workspace's verification receipts.

use std::{collections::BTreeSet, str::FromStr};

use serde::{Deserialize, Serialize};

use super::model::{VerificationFreshness, VerificationReceipt};
use super::receipts::{valid_digest, valid_gate_id, MAX_RECEIPTS};

#[derive(Clone, Debug)]
pub struct VerificationRequirement {
    gate_id: String,
    command_definition_digest: String,
}

impl VerificationRequirement {
    pub fn gate_id(&self) -> &str {
        &self.gate_id
    }
}

impl FromStr for VerificationRequirement {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (gate_id, digest) = value
            .split_once('@')
            .filter(|(gate_id, digest)| valid_gate_id(gate_id) && valid_digest(digest))
            .ok_or("expected GATE_ID@64_lowercase_hex_sha256")?;
        Ok(Self {
            gate_id: gate_id.to_owned(),
            command_definition_digest: digest.to_owned(),
        })
    }
}

pub fn validate_verification_requirements(
    requirements: &[VerificationRequirement],
) -> Result<(), &'static str> {
    if requirements.len() > MAX_RECEIPTS {
        return Err("too many required verification gates");
    }
    let mut ids = BTreeSet::new();
    if requirements.iter().any(|gate| !ids.insert(gate.gate_id())) {
        return Err("duplicate required verification gate ID");
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationCheck {
    pub gate_id: String,
    pub status: VerificationStatus,
}

impl VerificationCheck {
    pub fn passed(&self) -> bool {
        self.status == VerificationStatus::Passed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStatus {
    Passed,
    ReceiptsUnavailable,
    Missing,
    Duplicate,
    DefinitionMismatch,
    Stale,
    UnknownTree,
    Unsuccessful,
}

pub fn evaluate_verification(
    requirements: &[VerificationRequirement],
    receipts: Option<&[VerificationReceipt]>,
) -> Vec<VerificationCheck> {
    requirements
        .iter()
        .map(|requirement| VerificationCheck {
            gate_id: requirement.gate_id.clone(),
            status: verification_status(requirement, receipts),
        })
        .collect()
}

fn verification_status(
    requirement: &VerificationRequirement,
    receipts: Option<&[VerificationReceipt]>,
) -> VerificationStatus {
    let Some(receipts) = receipts else {
        return VerificationStatus::ReceiptsUnavailable;
    };
    let mut matching = receipts
        .iter()
        .filter(|receipt| receipt.gate_id == requirement.gate_id());
    let Some(receipt) = matching.next() else {
        return VerificationStatus::Missing;
    };
    if matching.next().is_some() {
        return VerificationStatus::Duplicate;
    }
    if receipt.command_definition_digest != requirement.command_definition_digest {
        return VerificationStatus::DefinitionMismatch;
    }
    match receipt.freshness {
        VerificationFreshness::Matches if receipt.exit_status == Some(0) => {
            VerificationStatus::Passed
        }
        VerificationFreshness::Matches => VerificationStatus::Unsuccessful,
        VerificationFreshness::Stale => VerificationStatus::Stale,
        VerificationFreshness::Unknown => VerificationStatus::UnknownTree,
    }
}
