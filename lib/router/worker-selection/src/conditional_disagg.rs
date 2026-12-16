// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conditional-disagg bypass policy.
//!
//! Decides whether a request should skip remote prefill and run prefill
//! locally on the chosen decode worker. The trait operates over summary
//! signals so future policies can plug in without changing the router call site.

use async_trait::async_trait;

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Default effective-ISL absolute threshold (tokens). A request bypasses to
/// AGG only if its net-new prefill stays under this cap.
pub const DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_THRESHOLD: usize = 2048;

/// Default effective-ISL ratio threshold. A request bypasses to AGG only if
/// `eff_isl / prompt_tokens` stays under this fraction.
pub const DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_RATIO_THRESHOLD: f64 = 0.7;

/// Default decode-to-prefill per-worker prefill rate ratio read by `prefill_only`.
pub const DEFAULT_CONDITIONAL_DISAGG_D_RATE_RATIO: f64 = 0.75;

/// Which conditional-disagg bypass policy to run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConditionalDisaggPolicyKind {
    /// Bypass when effective ISL is below both the absolute and ratio thresholds.
    #[default]
    IslBounding,
    /// Bypass when the chosen prefill worker is over the prefill-busy line.
    PrefillLoad,
    /// Bypass when either `isl_bounding` or `prefill_load` would bypass.
    IslOrLoad,
    /// Only requests whose original `max_tokens` is 1 are eligible. Bypass when the
    /// decode worker finishes the prompt before the prefill worker would, both
    /// measured as (queued prefill tokens + this request's tokens) / rate.
    PrefillOnly,
}

impl ConditionalDisaggPolicyKind {
    /// Whether decode routing reads decode-side cache for this policy. `prefill_only`
    /// recomputes the full prompt on decode, so decode routing stays load-only.
    pub fn reads_decode_cache(self) -> bool {
        !matches!(self, Self::PrefillOnly)
    }
}

impl fmt::Display for ConditionalDisaggPolicyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IslBounding => f.write_str("isl_bounding"),
            Self::PrefillLoad => f.write_str("prefill_load"),
            Self::IslOrLoad => f.write_str("isl_or_load"),
            Self::PrefillOnly => f.write_str("prefill_only"),
        }
    }
}

impl FromStr for ConditionalDisaggPolicyKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "isl_bounding" => Ok(Self::IslBounding),
            "prefill_load" => Ok(Self::PrefillLoad),
            "isl_or_load" => Ok(Self::IslOrLoad),
            "prefill_only" => Ok(Self::PrefillOnly),
            _ => Err(format!(
                "unknown conditional_disagg_policy: {s:?}, expected 'isl_bounding', 'prefill_load', 'isl_or_load', or 'prefill_only'"
            )),
        }
    }
}

pub fn default_conditional_disagg_eff_isl_threshold() -> usize {
    DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_THRESHOLD
}

pub fn default_conditional_disagg_eff_isl_ratio_threshold() -> f64 {
    DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_RATIO_THRESHOLD
}

pub fn default_conditional_disagg_d_rate_ratio() -> f64 {
    DEFAULT_CONDITIONAL_DISAGG_D_RATE_RATIO
}

/// The router configuration conditional disaggregation reads. Field names drop the
/// `conditional_disagg_` prefix of the flat configuration they come from.
#[derive(Debug, Clone, PartialEq)]
pub struct ConditionalDisaggConfig {
    /// Whether the prefill leg may bypass remote prefill.
    pub enabled: bool,
    /// Which bypass policy decides.
    pub policy: ConditionalDisaggPolicyKind,
    /// Effective ISL at or above which `isl_bounding` never bypasses.
    pub eff_isl_threshold: usize,
    /// Effective-to-total ISL ratio at or above which `isl_bounding` never bypasses.
    pub eff_isl_ratio_threshold: f64,
    /// Prefill-busy fraction the `prefill_load` policy reads; `None` disables the signal.
    pub prefill_busy_threshold: Option<f64>,
    /// Decode-busy fraction the gate reads; `None` disables it.
    pub decode_busy_threshold: Option<f64>,
    /// Decode/prefill per-worker prefill rate ratio `prefill_only` reads.
    pub d_rate_ratio: f64,
    /// `prefill_only` sends every eligible request to decode, ignoring load.
    pub force_decode: bool,
}

impl Default for ConditionalDisaggConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            policy: ConditionalDisaggPolicyKind::default(),
            eff_isl_threshold: default_conditional_disagg_eff_isl_threshold(),
            eff_isl_ratio_threshold: default_conditional_disagg_eff_isl_ratio_threshold(),
            prefill_busy_threshold: None,
            decode_busy_threshold: None,
            d_rate_ratio: default_conditional_disagg_d_rate_ratio(),
            force_decode: false,
        }
    }
}

/// Inputs passed to a `ConditionalDisaggPolicy` when deciding whether to
/// bypass remote prefill.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ConditionalDisaggDecisionInput {
    /// Total prompt token count.
    pub prompt_tokens: usize,

    /// Effective cache credit on the chosen decode worker, in weighted tokens.
    pub decode_chosen_cached_tokens: usize,

    /// Whether the prefill worker the router would pick for this request is
    /// over the prefill-busy line. `None` means the signal is unavailable.
    pub prefill_chosen_worker_busy: Option<bool>,

    /// Whether the decode worker the router would pick for this request is
    /// over the decode-busy line. `None` means the gate is disabled or the
    /// signal is unavailable.
    pub decode_chosen_worker_busy: Option<bool>,

    /// The request's `max_tokens` before the prefill leg forces it to 1.
    pub original_max_tokens: Option<u32>,

    /// Queued prefill tokens (router-tracked) on the prefill worker the router
    /// would pick. `None` means the signal is unavailable.
    pub prefill_chosen_load_tokens: Option<usize>,

    /// Prefix tokens that prefill worker already has, by the prefill router's index.
    pub prefill_chosen_cached_tokens: usize,

    /// Queued prefill tokens (router-tracked) on the chosen decode worker.
    /// `None` means the signal is unavailable.
    pub decode_chosen_load_tokens: Option<usize>,

    /// Requests in flight at the router whose original `max_tokens` is not 1
    /// (they decode). `None` means the count is unavailable.
    pub generating_in_flight: Option<usize>,
}

impl ConditionalDisaggDecisionInput {
    pub fn new(prompt_tokens: usize, decode_chosen_cached_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            decode_chosen_cached_tokens,
            prefill_chosen_worker_busy: None,
            decode_chosen_worker_busy: None,
            original_max_tokens: None,
            prefill_chosen_load_tokens: None,
            prefill_chosen_cached_tokens: 0,
            decode_chosen_load_tokens: None,
            generating_in_flight: None,
        }
    }

    pub fn with_original_max_tokens(mut self, max_tokens: Option<u32>) -> Self {
        self.original_max_tokens = max_tokens;
        self
    }

    pub fn with_prefill_chosen_load(mut self, load_tokens: usize, cached_tokens: usize) -> Self {
        self.prefill_chosen_load_tokens = Some(load_tokens);
        self.prefill_chosen_cached_tokens = cached_tokens;
        self
    }

    pub fn with_decode_chosen_load_tokens(mut self, load_tokens: Option<usize>) -> Self {
        self.decode_chosen_load_tokens = load_tokens;
        self
    }

    pub fn with_generating_in_flight(mut self, count: Option<usize>) -> Self {
        self.generating_in_flight = count;
        self
    }

    pub fn with_prefill_chosen_worker_busy(mut self, busy: Option<bool>) -> Self {
        self.prefill_chosen_worker_busy = busy;
        self
    }

    pub fn with_decode_chosen_worker_busy(mut self, busy: Option<bool>) -> Self {
        self.decode_chosen_worker_busy = busy;
        self
    }

    /// Effective net-new prefill in tokens after the decode-side weighted
    /// cache hit is subtracted.
    pub fn net_new_tokens(self) -> usize {
        self.prompt_tokens
            .saturating_sub(self.decode_chosen_cached_tokens.min(self.prompt_tokens))
    }
}

#[async_trait]
pub trait ConditionalDisaggPolicy: Send + Sync {
    fn is_enabled(&self) -> bool;

    /// Decide whether the request should skip remote prefill.
    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool;

    /// True iff this policy consumes
    /// [`ConditionalDisaggDecisionInput::prefill_chosen_worker_busy`].
    fn needs_prefill_worker_busy(&self) -> bool {
        false
    }

    /// Cheap pre-check on the original `max_tokens`; `false` skips every probe.
    fn is_eligible(&self, _original_max_tokens: Option<u32>) -> bool {
        true
    }

    /// True iff this policy consumes the prefill and decode load-token fields.
    fn needs_worker_load_tokens(&self) -> bool {
        false
    }

    /// Whether decode routing reads decode-side cache under this policy.
    fn reads_decode_cache(&self) -> bool {
        true
    }
}

/// Build the configured conditional-disagg policy. Returns a disabled policy
/// when conditional disagg is not enabled.
pub fn make_conditional_disagg_policy(
    config: Option<&ConditionalDisaggConfig>,
) -> Box<dyn ConditionalDisaggPolicy> {
    let Some(config) = config else {
        return Box::new(IslBoundingPolicy::disabled());
    };
    match config.policy {
        ConditionalDisaggPolicyKind::IslBounding => {
            Box::new(IslBoundingPolicy::from_config(config))
        }
        ConditionalDisaggPolicyKind::PrefillLoad => {
            Box::new(PrefillLoadPolicy::from_config(config))
        }
        ConditionalDisaggPolicyKind::IslOrLoad => Box::new(IslOrLoadPolicy::from_config(config)),
        ConditionalDisaggPolicyKind::PrefillOnly => {
            Box::new(PrefillOnlyPolicy::from_config(config))
        }
    }
}

pub fn policy_needs_prefill_worker_busy(config: Option<&ConditionalDisaggConfig>) -> bool {
    make_conditional_disagg_policy(config).needs_prefill_worker_busy()
}

/// v1 conditional-disagg policy. Bypasses to AGG when the request is both
/// small in absolute net-new prefill and mostly cached on the decode worker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IslBoundingPolicy {
    enabled: bool,
    eff_isl_threshold: usize,
    eff_isl_ratio_threshold: f64,
}

impl IslBoundingPolicy {
    pub fn new(enabled: bool, eff_isl_threshold: usize, eff_isl_ratio_threshold: f64) -> Self {
        Self {
            enabled,
            eff_isl_threshold,
            eff_isl_ratio_threshold,
        }
    }

    pub fn from_config(config: &ConditionalDisaggConfig) -> Self {
        Self {
            enabled: config.enabled,
            eff_isl_threshold: config.eff_isl_threshold,
            eff_isl_ratio_threshold: config.eff_isl_ratio_threshold,
        }
    }

    pub fn disabled() -> Self {
        Self {
            enabled: false,
            eff_isl_threshold: DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_THRESHOLD,
            eff_isl_ratio_threshold: DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_RATIO_THRESHOLD,
        }
    }
}

impl Default for IslBoundingPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

#[async_trait]
impl ConditionalDisaggPolicy for IslBoundingPolicy {
    fn is_enabled(&self) -> bool {
        self.enabled
    }

    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool {
        if !self.enabled {
            return false;
        }
        let eff_isl = input.net_new_tokens();
        if eff_isl >= self.eff_isl_threshold {
            return false;
        }
        let denom = input.prompt_tokens.max(1) as f64;
        let ratio = eff_isl as f64 / denom;
        ratio < self.eff_isl_ratio_threshold
    }
}

/// v1.5 conditional-disagg policy. Bypasses to AGG when the prefill worker
/// the router would pick for this request is already over the prefill-busy line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillLoadPolicy {
    enabled: bool,
}

impl PrefillLoadPolicy {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    pub fn from_config(config: &ConditionalDisaggConfig) -> Self {
        Self {
            enabled: config.enabled,
        }
    }

    pub fn disabled() -> Self {
        Self { enabled: false }
    }
}

impl Default for PrefillLoadPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

#[async_trait]
impl ConditionalDisaggPolicy for PrefillLoadPolicy {
    fn is_enabled(&self) -> bool {
        self.enabled
    }

    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool {
        if !self.enabled {
            return false;
        }
        input.prefill_chosen_worker_busy.unwrap_or(false)
    }

    fn needs_prefill_worker_busy(&self) -> bool {
        self.enabled
    }
}

/// v1.5 composition policy: bypass when either the ISL policy or the load
/// policy wants bypass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IslOrLoadPolicy {
    isl: IslBoundingPolicy,
    load: PrefillLoadPolicy,
}

impl IslOrLoadPolicy {
    pub fn new(isl: IslBoundingPolicy, load: PrefillLoadPolicy) -> Self {
        Self { isl, load }
    }

    pub fn from_config(config: &ConditionalDisaggConfig) -> Self {
        Self {
            isl: IslBoundingPolicy::from_config(config),
            load: PrefillLoadPolicy::from_config(config),
        }
    }

    pub fn disabled() -> Self {
        Self {
            isl: IslBoundingPolicy::disabled(),
            load: PrefillLoadPolicy::disabled(),
        }
    }
}

impl Default for IslOrLoadPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

#[async_trait]
impl ConditionalDisaggPolicy for IslOrLoadPolicy {
    fn is_enabled(&self) -> bool {
        self.isl.is_enabled() || self.load.is_enabled()
    }

    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool {
        self.isl.should_bypass_remote_prefill(input).await
            || self.load.should_bypass_remote_prefill(input).await
    }

    fn needs_prefill_worker_busy(&self) -> bool {
        self.isl.needs_prefill_worker_busy() || self.load.needs_prefill_worker_busy()
    }
}

/// Warm-up (prefill-only) policy. Only requests whose original `max_tokens` is 1
/// are eligible; they bypass when no request that decodes is in flight and the
/// decode worker would finish the prompt first. A decoding batch on the decode
/// worker would stall behind a local prefill, which this cost model does not price.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefillOnlyPolicy {
    enabled: bool,
    d_rate_ratio: f64,
    force_decode: bool,
}

/// `prefill_only` work on each side, in prompt tokens at that side's own rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillOnlyWork {
    /// Queued prefill tokens on the prefill worker plus this request's uncached tokens.
    pub prefill_tokens: usize,
    /// Queued prefill tokens on the decode worker plus this request's full prompt.
    pub decode_tokens: usize,
}

impl PrefillOnlyPolicy {
    pub fn new(enabled: bool, d_rate_ratio: f64) -> Self {
        Self {
            enabled,
            d_rate_ratio,
            force_decode: false,
        }
    }

    /// Every eligible request goes to decode (accuracy checks of the decode path).
    pub fn with_force_decode(mut self, force_decode: bool) -> Self {
        self.force_decode = force_decode;
        self
    }

    pub fn from_config(config: &ConditionalDisaggConfig) -> Self {
        Self::new(config.enabled, config.d_rate_ratio).with_force_decode(config.force_decode)
    }

    pub fn disabled() -> Self {
        Self::new(false, DEFAULT_CONDITIONAL_DISAGG_D_RATE_RATIO)
    }

    /// Each side's work in prompt tokens; `None` when either load signal is missing.
    /// The prefill side reads cached prefixes wherever they were computed, so its
    /// cost drops by the larger overlap; decode recomputes the whole prompt.
    pub fn work(input: ConditionalDisaggDecisionInput) -> Option<PrefillOnlyWork> {
        let prompt = input.prompt_tokens;
        let overlap = input
            .prefill_chosen_cached_tokens
            .max(input.decode_chosen_cached_tokens)
            .min(prompt);
        Some(PrefillOnlyWork {
            prefill_tokens: input
                .prefill_chosen_load_tokens?
                .saturating_add(prompt - overlap),
            decode_tokens: input.decode_chosen_load_tokens?.saturating_add(prompt),
        })
    }

    /// Decode finishes first iff `decode / r_D < prefill / r_P`, i.e.
    /// `decode < d_rate_ratio * prefill`; a tie stays on prefill.
    pub fn decode_finishes_first(&self, work: PrefillOnlyWork) -> bool {
        (work.decode_tokens as f64) < self.d_rate_ratio * work.prefill_tokens as f64
    }
}

impl Default for PrefillOnlyPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

#[async_trait]
impl ConditionalDisaggPolicy for PrefillOnlyPolicy {
    fn is_enabled(&self) -> bool {
        self.enabled
    }

    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool {
        self.is_eligible(input.original_max_tokens)
            && (self.force_decode
                || (input.generating_in_flight == Some(0)
                    && Self::work(input).is_some_and(|work| self.decode_finishes_first(work))))
    }

    fn is_eligible(&self, original_max_tokens: Option<u32>) -> bool {
        self.enabled && original_max_tokens == Some(1)
    }

    fn needs_worker_load_tokens(&self) -> bool {
        self.enabled
    }

    fn reads_decode_cache(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(prompt_tokens: usize, cached_tokens: usize) -> ConditionalDisaggDecisionInput {
        ConditionalDisaggDecisionInput::new(prompt_tokens, cached_tokens)
    }

    fn input_from_blocks(
        prompt_tokens: usize,
        overlap_blocks: u32,
        block_size: usize,
    ) -> ConditionalDisaggDecisionInput {
        input(
            prompt_tokens,
            (overlap_blocks as usize).saturating_mul(block_size),
        )
    }

    #[tokio::test]
    async fn disabled_never_bypasses() {
        let policy = IslBoundingPolicy::new(false, 2048, 0.7);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_from_blocks(100, 0, 64))
                .await
        );
    }

    #[tokio::test]
    async fn small_and_mostly_cached_bypasses() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.7);
        assert!(
            policy
                .should_bypass_remote_prefill(input_from_blocks(1000, 14, 64))
                .await
        );
    }

    #[tokio::test]
    async fn large_eff_isl_does_not_bypass_even_if_ratio_low() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.99);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_from_blocks(100_000, 1000, 64))
                .await
        );
    }

    #[tokio::test]
    async fn small_eff_isl_but_ratio_at_or_above_threshold_does_not_bypass() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.7);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_from_blocks(200, 0, 64))
                .await
        );
    }

    #[tokio::test]
    async fn boundary_eff_isl_equals_threshold_does_not_bypass() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.99);
        // 1000 cached blocks of 64 leave exactly 2048 new tokens, at a ratio far below 0.99, so
        // only the threshold comparison can refuse the bypass.
        assert!(
            !policy
                .should_bypass_remote_prefill(input_from_blocks(66_048, 1000, 64))
                .await
        );
    }

    #[tokio::test]
    async fn zero_prompt_tokens_does_not_panic() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.7);
        assert!(
            policy
                .should_bypass_remote_prefill(input_from_blocks(0, 0, 64))
                .await
        );
    }

    #[tokio::test]
    async fn overlap_exceeding_prompt_clamps_to_zero_eff_isl() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.7);
        assert!(
            policy
                .should_bypass_remote_prefill(input_from_blocks(500, 10, 64))
                .await
        );
    }

    #[tokio::test]
    async fn weighted_cached_tokens_do_not_round_up_to_full_block() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.99);
        assert!(!policy.should_bypass_remote_prefill(input(2100, 48)).await);
    }

    fn input_with_busy(
        prompt_tokens: usize,
        overlap_blocks: u32,
        block_size: usize,
        busy: Option<bool>,
    ) -> ConditionalDisaggDecisionInput {
        input_from_blocks(prompt_tokens, overlap_blocks, block_size)
            .with_prefill_chosen_worker_busy(busy)
    }

    #[tokio::test]
    async fn prefill_load_disabled_never_bypasses() {
        let policy = PrefillLoadPolicy::new(false);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_with_busy(1000, 0, 64, Some(true)))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_load_signal_none_does_not_bypass() {
        let policy = PrefillLoadPolicy::new(true);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_with_busy(1000, 0, 64, None))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_load_worker_calm_does_not_bypass() {
        let policy = PrefillLoadPolicy::new(true);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_with_busy(1000, 0, 64, Some(false)))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_load_worker_busy_bypasses() {
        let policy = PrefillLoadPolicy::new(true);
        assert!(
            policy
                .should_bypass_remote_prefill(input_with_busy(1000, 0, 64, Some(true)))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_load_independent_of_isl_fields() {
        let policy = PrefillLoadPolicy::new(true);
        assert!(
            policy
                .should_bypass_remote_prefill(input_with_busy(100_000, 0, 64, Some(true)))
                .await
        );
        assert!(
            !policy
                .should_bypass_remote_prefill(input_with_busy(100_000, 0, 64, Some(false)))
                .await
        );
    }

    fn small_input(busy: Option<bool>) -> ConditionalDisaggDecisionInput {
        input_with_busy(1000, 14, 64, busy)
    }

    fn large_input(busy: Option<bool>) -> ConditionalDisaggDecisionInput {
        input_with_busy(100_000, 0, 64, busy)
    }

    fn enabled_or_policy() -> IslOrLoadPolicy {
        IslOrLoadPolicy::new(
            IslBoundingPolicy::new(true, 2048, 0.7),
            PrefillLoadPolicy::new(true),
        )
    }

    #[tokio::test]
    async fn isl_or_load_small_and_calm_bypasses_via_isl() {
        assert!(
            enabled_or_policy()
                .should_bypass_remote_prefill(small_input(Some(false)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_load_small_and_busy_bypasses() {
        assert!(
            enabled_or_policy()
                .should_bypass_remote_prefill(small_input(Some(true)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_load_large_and_calm_does_not_bypass() {
        assert!(
            !enabled_or_policy()
                .should_bypass_remote_prefill(large_input(Some(false)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_load_large_and_busy_bypasses_via_load() {
        assert!(
            enabled_or_policy()
                .should_bypass_remote_prefill(large_input(Some(true)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_load_disabled_never_bypasses() {
        let policy = IslOrLoadPolicy::disabled();
        assert!(
            !policy
                .should_bypass_remote_prefill(small_input(Some(true)))
                .await
        );
        assert!(
            !policy
                .should_bypass_remote_prefill(large_input(Some(true)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_load_signal_none_falls_back_to_isl_only() {
        let policy = enabled_or_policy();
        assert!(policy.should_bypass_remote_prefill(small_input(None)).await);
        assert!(!policy.should_bypass_remote_prefill(large_input(None)).await);
    }

    fn warmup_input(
        prompt_tokens: usize,
        prefill_load: usize,
        prefill_cached: usize,
        decode_load: usize,
    ) -> ConditionalDisaggDecisionInput {
        input(prompt_tokens, 0)
            .with_original_max_tokens(Some(1))
            .with_prefill_chosen_load(prefill_load, prefill_cached)
            .with_decode_chosen_load_tokens(Some(decode_load))
            .with_generating_in_flight(Some(0))
    }

    fn prefill_only(ratio: f64) -> PrefillOnlyPolicy {
        PrefillOnlyPolicy::new(true, ratio)
    }

    #[test]
    fn prefill_only_kind_round_trips_and_keeps_decode_load_only() {
        let kind: ConditionalDisaggPolicyKind = "prefill_only".parse().unwrap();
        assert_eq!(kind, ConditionalDisaggPolicyKind::PrefillOnly);
        assert_eq!(kind.to_string(), "prefill_only");
        assert!(!kind.reads_decode_cache());
        for other in [
            ConditionalDisaggPolicyKind::IslBounding,
            ConditionalDisaggPolicyKind::PrefillLoad,
            ConditionalDisaggPolicyKind::IslOrLoad,
        ] {
            assert!(other.reads_decode_cache());
        }
        let config = ConditionalDisaggConfig {
            enabled: true,
            policy: ConditionalDisaggPolicyKind::PrefillOnly,
            ..Default::default()
        };
        assert_eq!(config.d_rate_ratio, 0.75);
        let policy = make_conditional_disagg_policy(Some(&config));
        assert!(policy.is_enabled());
        assert!(policy.needs_worker_load_tokens());
        assert!(!policy.reads_decode_cache());
        assert!(!policy.needs_prefill_worker_busy());
    }

    #[test]
    fn prefill_only_is_eligible_only_for_original_max_tokens_one() {
        let policy = prefill_only(0.75);
        assert!(policy.is_eligible(Some(1)));
        for max_tokens in [None, Some(0), Some(2), Some(4096)] {
            assert!(!policy.is_eligible(max_tokens), "{max_tokens:?}");
        }
        assert!(!PrefillOnlyPolicy::disabled().is_eligible(Some(1)));
        // Other policies keep running their probes for every request.
        assert!(IslBoundingPolicy::new(true, 2048, 0.7).is_eligible(None));
        assert!(PrefillLoadPolicy::new(true).is_eligible(Some(16)));
    }

    #[tokio::test]
    async fn prefill_only_never_bypasses_a_request_that_decodes() {
        let policy = prefill_only(0.75);
        let decoding = warmup_input(1000, 1_000_000, 0, 0).with_original_max_tokens(Some(16));
        assert!(!policy.should_bypass_remote_prefill(decoding).await);
        let unset = warmup_input(1000, 1_000_000, 0, 0).with_original_max_tokens(None);
        assert!(!policy.should_bypass_remote_prefill(unset).await);
    }

    #[tokio::test]
    async fn prefill_only_keeps_idle_prefill_on_prefill() {
        // D is slower: with both sides idle, P finishes first.
        let policy = prefill_only(0.75);
        assert!(
            !policy
                .should_bypass_remote_prefill(warmup_input(1000, 0, 0, 0))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_only_moves_to_decode_when_prefill_is_queued() {
        // D: 1000 tokens; P: (4000 + 1000) * 0.75 = 3750 rate-adjusted.
        let policy = prefill_only(0.75);
        assert!(
            policy
                .should_bypass_remote_prefill(warmup_input(1000, 4000, 0, 0))
                .await
        );
        assert_eq!(
            PrefillOnlyPolicy::work(warmup_input(1000, 4000, 0, 0)),
            Some(PrefillOnlyWork {
                prefill_tokens: 5000,
                decode_tokens: 1000,
            })
        );
    }

    #[tokio::test]
    async fn prefill_only_counts_queued_decode_prefill() {
        // D: 3000 + 1000 = 4000 > 3750.
        let policy = prefill_only(0.75);
        assert!(
            !policy
                .should_bypass_remote_prefill(warmup_input(1000, 4000, 0, 3000))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_only_prefill_cost_subtracts_the_larger_overlap() {
        let policy = prefill_only(0.75);
        // No cache: P (1000 + 1000) * 0.75 = 1500 > D 1000.
        assert!(
            policy
                .should_bypass_remote_prefill(warmup_input(1000, 1000, 0, 0))
                .await
        );
        // P-side hit of 800: P (1000 + 200) * 0.75 = 900 < D 1000.
        assert!(
            !policy
                .should_bypass_remote_prefill(warmup_input(1000, 1000, 800, 0))
                .await
        );
        // A decode-side hit counts the same; the larger one wins.
        let decode_hit = input(1000, 800)
            .with_original_max_tokens(Some(1))
            .with_prefill_chosen_load(1000, 100)
            .with_decode_chosen_load_tokens(Some(0));
        assert!(!policy.should_bypass_remote_prefill(decode_hit).await);
        assert_eq!(
            PrefillOnlyPolicy::work(decode_hit),
            Some(PrefillOnlyWork {
                prefill_tokens: 1200,
                // Decode recomputes the whole prompt whatever it has cached.
                decode_tokens: 1000,
            })
        );
    }

    #[tokio::test]
    async fn prefill_only_equal_finish_stays_on_prefill() {
        // P (250 + 750) * 0.75 = 750 == D 750.
        let policy = prefill_only(0.75);
        assert!(
            !policy
                .should_bypass_remote_prefill(warmup_input(750, 250, 0, 0))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_only_reads_d_rate_ratio() {
        let input = warmup_input(1000, 1, 0, 0);
        assert!(prefill_only(1.0).should_bypass_remote_prefill(input).await);
        assert!(!prefill_only(0.5).should_bypass_remote_prefill(input).await);
    }

    #[tokio::test]
    async fn prefill_only_force_decode_sends_every_eligible_request_to_decode() {
        let config = ConditionalDisaggConfig {
            enabled: true,
            policy: ConditionalDisaggPolicyKind::PrefillOnly,
            force_decode: true,
            ..Default::default()
        };
        let policy = PrefillOnlyPolicy::from_config(&config);
        // Idle prefill with a full hit, and no load signals at all: still decode.
        assert!(
            policy
                .should_bypass_remote_prefill(warmup_input(1000, 0, 1000, 0))
                .await
        );
        let unsignalled =
            ConditionalDisaggDecisionInput::new(1000, 0).with_original_max_tokens(Some(1));
        assert!(policy.should_bypass_remote_prefill(unsignalled).await);
        let decodes = warmup_input(1000, 0, 0, 0).with_original_max_tokens(Some(2));
        assert!(!policy.should_bypass_remote_prefill(decodes).await);
        assert!(
            !PrefillOnlyPolicy::from_config(&ConditionalDisaggConfig {
                force_decode: false,
                ..config
            })
            .should_bypass_remote_prefill(warmup_input(1000, 0, 1000, 0))
            .await
        );
    }

    #[tokio::test]
    async fn prefill_only_stays_on_prefill_while_a_request_decodes() {
        // Prefill is far behind, so only the in-flight count keeps the request there.
        let policy = prefill_only(0.75);
        let queued = warmup_input(1000, 1_000_000, 0, 0);
        assert!(policy.should_bypass_remote_prefill(queued).await);
        for count in [Some(1), Some(90), None] {
            let decoding = queued.with_generating_in_flight(count);
            assert!(!policy.should_bypass_remote_prefill(decoding).await, "{count:?}");
        }
        // force_decode is an accuracy switch for the decode path: it ignores the count.
        let forced = prefill_only(0.75).with_force_decode(true);
        assert!(
            forced
                .should_bypass_remote_prefill(queued.with_generating_in_flight(Some(90)))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_only_missing_load_signal_does_not_bypass() {
        let policy = prefill_only(0.75);
        let no_decode = warmup_input(1000, 1_000_000, 0, 0).with_decode_chosen_load_tokens(None);
        assert!(!policy.should_bypass_remote_prefill(no_decode).await);
        let no_prefill = input(1000, 0)
            .with_original_max_tokens(Some(1))
            .with_decode_chosen_load_tokens(Some(0));
        assert!(!policy.should_bypass_remote_prefill(no_prefill).await);
        assert!(
            !PrefillOnlyPolicy::new(false, 0.75)
                .should_bypass_remote_prefill(warmup_input(1000, 1_000_000, 0, 0))
                .await
        );
    }
}
