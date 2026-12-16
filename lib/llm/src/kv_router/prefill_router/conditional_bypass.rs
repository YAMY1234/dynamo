// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn};
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_worker_selection::host::{ConditionalDisaggDecisionInput, PrefillOnlyPolicy};
use futures::StreamExt;

use super::PrefillRouter;
use crate::kv_router::routing_host::{PrefillRouteLoad, RoutePlan, RoutePlanSignals, is_cancelled};
use dynamo_frontend_protocols::{
    request_state::tracker::RequestPhase,
    worker::llm_backend::{LLMEngineOutput, PreprocessedRequest},
};

const PREFILL_ONLY_SUMMARY_INTERVAL: Duration = Duration::from_secs(10);

/// Cumulative counts for policies with an eligibility pre-check (`prefill_only`),
/// logged at most every [`PREFILL_ONLY_SUMMARY_INTERVAL`].
#[derive(Debug, Default)]
pub(super) struct BypassStats {
    eligible: AtomicU64,
    bypassed: AtomicU64,
    prefill_tokens: AtomicU64,
    decode_tokens: AtomicU64,
    last_log_ms: AtomicU64,
    origin: std::sync::OnceLock<Instant>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BypassCounts {
    pub eligible: u64,
    pub bypassed: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
}

impl BypassStats {
    /// Count one decided eligible request; returns the totals when a summary is due.
    pub(super) fn record(&self, prompt_tokens: usize, bypass: bool) -> Option<BypassCounts> {
        let tokens = prompt_tokens as u64;
        self.eligible.fetch_add(1, Ordering::Relaxed);
        if bypass {
            self.bypassed.fetch_add(1, Ordering::Relaxed);
            self.decode_tokens.fetch_add(tokens, Ordering::Relaxed);
        } else {
            self.prefill_tokens.fetch_add(tokens, Ordering::Relaxed);
        }
        let now_ms = self.origin.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1;
        let last = self.last_log_ms.load(Ordering::Relaxed);
        let due = last == 0
            || now_ms.saturating_sub(last) >= PREFILL_ONLY_SUMMARY_INTERVAL.as_millis() as u64;
        (due && self
            .last_log_ms
            .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok())
        .then(|| self.counts())
    }

    pub(super) fn counts(&self) -> BypassCounts {
        BypassCounts {
            eligible: self.eligible.load(Ordering::Relaxed),
            bypassed: self.bypassed.load(Ordering::Relaxed),
            prefill_tokens: self.prefill_tokens.load(Ordering::Relaxed),
            decode_tokens: self.decode_tokens.load(Ordering::Relaxed),
        }
    }
}

/// Requests that decode (original `max_tokens` != 1), counted from router entry
/// until their response stream is dropped. `prefill_only` bypasses only at zero.
#[derive(Debug, Default)]
pub(super) struct GeneratingInFlight(Arc<AtomicUsize>);

pub(super) struct GeneratingGuard(Arc<AtomicUsize>);

impl GeneratingInFlight {
    pub(super) fn enter(&self) -> GeneratingGuard {
        self.0.fetch_add(1, Ordering::Relaxed);
        GeneratingGuard(self.0.clone())
    }

    pub(super) fn count(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

impl GeneratingGuard {
    pub(super) fn hold_until_end(
        self,
        response_stream: ManyOut<Annotated<LLMEngineOutput>>,
    ) -> ManyOut<Annotated<LLMEngineOutput>> {
        let ctx = response_stream.context();
        let held = response_stream.map(move |item| {
            let _guard = &self;
            item
        });
        ResponseStream::new(Box::pin(held), ctx)
    }
}

impl Drop for GeneratingGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// An admitted decode route selected by `RoutingHost` together with the
/// conditional-disagg policy's diagnostic signals.
pub(super) struct ConditionalDisaggDecodeDecision {
    pub plan: RoutePlan,
    pub overlap_tokens: usize,
    pub net_new_tokens: usize,
}

fn decode_gate_allows_bypass(
    policy_says_bypass: bool,
    decode_gate_configured: bool,
    decode_busy: Option<bool>,
) -> bool {
    policy_says_bypass && (!decode_gate_configured || matches!(decode_busy, Some(false)))
}

impl PrefillRouter {
    /// Preview one decode route, then admit it only when the topology policy
    /// chooses local decode.
    pub(super) async fn plan_conditional_disagg_decode(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        request_id: &str,
    ) -> Result<Option<ConditionalDisaggDecodeDecision>> {
        // The one check a request that the policy can never bypass pays.
        let original_max_tokens = request.stop_conditions.max_tokens;
        if !self
            .conditional_disagg_policy
            .is_eligible(original_max_tokens)
        {
            return Ok(None);
        }

        // Conditional disagg chooses a cache-hot decode worker, so it only
        // applies to a KV-routed decode set.
        if !self.decode_router_mode.is_kv_routing() {
            return Ok(None);
        }

        if request
            .routing
            .as_ref()
            .is_some_and(|routing| routing.prefill_worker_id.is_some())
        {
            tracing::debug!(
                request_id,
                "Skipping conditional disagg because request has a preselected prefill worker"
            );
            return Ok(None);
        }

        let Some(decode_host) = self.decode_routing_host.get() else {
            tracing::debug!(
                request_id,
                "Skipping conditional disagg because decode RoutingHost is unavailable"
            );
            return Ok(None);
        };

        let (routing_token_ids, _) = request.block_mm_routing_info();
        if routing_token_ids.is_empty() {
            return Ok(None);
        }

        let preview = decode_host
            .preview_kv_route(request, RequestPhase::Decode)
            .await?;
        let signals = preview.signals;
        let mut input =
            ConditionalDisaggDecisionInput::new(routing_token_ids.len(), signals.cached_tokens)
                .with_original_max_tokens(original_max_tokens);
        let mut prefill_route = None;
        if self.conditional_disagg_policy.needs_worker_load_tokens() {
            prefill_route = match self.peek_prefill_route_load(request).await {
                Ok(load) => load,
                Err(error) if is_cancelled(&error) => return Err(error),
                Err(error) => {
                    tracing::debug!(
                        request_id,
                        %error,
                        "Conditional disagg prefill-load probe failed; treating load as unavailable"
                    );
                    None
                }
            };
            if let Some(load) = prefill_route {
                input =
                    input.with_prefill_chosen_load(load.active_prefill_tokens, load.cached_tokens);
            }
            input = input
                .with_decode_chosen_load_tokens(signals.active_prefill_tokens)
                .with_generating_in_flight(Some(self.generating_in_flight.count()));
        }
        if self.conditional_disagg_policy.needs_prefill_worker_busy() {
            let busy = match self.peek_prefill_chosen_worker_busy(request).await {
                Ok(busy) => busy,
                Err(error) if is_cancelled(&error) => return Err(error),
                Err(error) => {
                    tracing::debug!(
                        request_id,
                        %error,
                        "Conditional disagg prefill-load probe failed; treating load as unavailable"
                    );
                    None
                }
            };
            tracing::debug!(
                request_id,
                prefill_chosen_worker_busy = ?busy,
                "Conditional disagg prefill-load condition inspected selected prefill worker"
            );
            input = input.with_prefill_chosen_worker_busy(busy);
        }
        let net_new_tokens = input.net_new_tokens();
        let overlap_tokens =
            (signals.overlap_blocks as usize) * (decode_host.kv_router().block_size() as usize);

        let policy_says_bypass = self
            .conditional_disagg_policy
            .should_bypass_remote_prefill(input)
            .await;
        let decode_gate_configured = self.conditional_disagg_decode_busy_threshold.is_some();
        let decode_busy = if policy_says_bypass {
            self.conditional_disagg_decode_busy_threshold
                .and_then(|threshold| signals.decode_load_exceeds(threshold))
        } else {
            None
        };
        input = input.with_decode_chosen_worker_busy(decode_busy);

        let bypass =
            decode_gate_allows_bypass(policy_says_bypass, decode_gate_configured, decode_busy);
        let decode_gate_decision = if !policy_says_bypass {
            "bypass_declined_by_policy"
        } else if !decode_gate_configured {
            "bypass_allowed_decode_gate_disabled"
        } else if decode_busy.is_none() {
            "bypass_denied_decode_busy_unknown"
        } else if decode_busy == Some(true) {
            "bypass_denied_decode_busy"
        } else {
            "bypass_allowed_decode_not_busy"
        };

        log_conditional_disagg_decision(
            request_id,
            signals,
            net_new_tokens,
            overlap_tokens,
            input,
            decode_busy,
            self.conditional_disagg_decode_busy_threshold,
            decode_gate_decision,
            bypass,
        );
        if self.conditional_disagg_policy.needs_worker_load_tokens() {
            let work = PrefillOnlyPolicy::work(input);
            tracing::debug!(
                request_id,
                original_max_tokens = ?input.original_max_tokens,
                prompt_tokens = input.prompt_tokens,
                prefill_worker_id = prefill_route.map(|load| load.worker.worker_id),
                prefill_dp_rank = prefill_route.map(|load| load.worker.dp_rank),
                prefill_load_tokens = ?input.prefill_chosen_load_tokens,
                prefill_cached_tokens = input.prefill_chosen_cached_tokens,
                decode_worker_id = signals.worker.worker_id,
                decode_dp_rank = signals.worker.dp_rank,
                decode_load_tokens = ?input.decode_chosen_load_tokens,
                decode_cached_tokens = input.decode_chosen_cached_tokens,
                prefill_work_tokens = ?work.map(|work| work.prefill_tokens),
                decode_work_tokens = ?work.map(|work| work.decode_tokens),
                generating_in_flight = ?input.generating_in_flight,
                bypass,
                "Conditional disagg prefill-only decision"
            );
            if let Some(counts) = self.bypass_stats.record(input.prompt_tokens, bypass) {
                tracing::info!(
                    eligible = counts.eligible,
                    bypassed = counts.bypassed,
                    prefill_prompt_tokens = counts.prefill_tokens,
                    decode_prompt_tokens = counts.decode_tokens,
                    generating_in_flight = ?input.generating_in_flight,
                    "Conditional disagg prefill-only totals"
                );
            }
        }

        if bypass {
            let plan = decode_host
                .plan_kv_route_from_preview(request, preview)
                .await?;
            if let Some(load) = prefill_route {
                // The prefix computed on decode is readable by prefill from the
                // shared cache: index it where this request would have run.
                self.record_bypassed_prefix(request, request_id, load).await;
            }
            return Ok(Some(ConditionalDisaggDecodeDecision {
                plan,
                overlap_tokens,
                net_new_tokens,
            }));
        }

        Ok(None)
    }

    async fn peek_prefill_route_load(
        &self,
        request: &SingleIn<PreprocessedRequest>,
    ) -> Result<Option<PrefillRouteLoad>> {
        let Some(binding) = self.binding.load_full() else {
            return Ok(None);
        };
        binding.router.prefill_route_load(request).await
    }

    async fn record_bypassed_prefix(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        request_id: &str,
        load: PrefillRouteLoad,
    ) {
        let Some(binding) = self.binding.load_full() else {
            return;
        };
        if let Err(error) = binding
            .router
            .record_query_only_prefix(request, load.worker)
            .await
        {
            tracing::debug!(
                request_id,
                %error,
                "Conditional disagg could not index the bypassed prefix on prefill"
            );
        }
    }

    async fn peek_prefill_chosen_worker_busy(
        &self,
        request: &SingleIn<PreprocessedRequest>,
    ) -> Result<Option<bool>> {
        let Some(threshold) = self.conditional_disagg_prefill_busy_threshold else {
            return Ok(None);
        };
        let Some(binding) = self.binding.load_full() else {
            return Ok(None);
        };
        Ok(Some(
            binding
                .router
                .prefill_worker_busy(request, threshold)
                .await?,
        ))
    }
}

#[expect(clippy::too_many_arguments)]
fn log_conditional_disagg_decision(
    request_id: &str,
    signals: RoutePlanSignals,
    net_new_tokens: usize,
    overlap_tokens: usize,
    input: ConditionalDisaggDecisionInput,
    decode_busy: Option<bool>,
    decode_busy_threshold: Option<f64>,
    decode_gate_decision: &str,
    bypass: bool,
) {
    tracing::debug!(
        request_id,
        worker_id = signals.worker.worker_id,
        dp_rank = signals.worker.dp_rank,
        prompt_tokens = input.prompt_tokens,
        net_new_tokens,
        overlap_tokens,
        prefill_chosen_worker_busy = ?input.prefill_chosen_worker_busy,
        decode_chosen_worker_busy = ?decode_busy,
        cached_tokens = signals.cached_tokens,
        potential_decode_blocks = signals.potential_decode_blocks,
        decode_busy_threshold = ?decode_busy_threshold,
        decode_gate_decision,
        bypass,
        "Conditional disagg decision"
    );
}

#[cfg(test)]
mod tests {
    use super::{BypassCounts, BypassStats, decode_gate_allows_bypass};

    #[test]
    fn bypass_stats_count_both_sides_and_rate_limit_the_summary() {
        let stats = BypassStats::default();
        let first = stats.record(100, false).expect("first decision logs");
        assert_eq!(
            first,
            BypassCounts {
                eligible: 1,
                bypassed: 0,
                prefill_tokens: 100,
                decode_tokens: 0,
            }
        );
        // Within the interval: counted, not logged.
        assert!(stats.record(40, true).is_none());
        assert_eq!(
            stats.counts(),
            BypassCounts {
                eligible: 2,
                bypassed: 1,
                prefill_tokens: 100,
                decode_tokens: 40,
            }
        );
    }

    #[test]
    fn decode_gate_calm_and_policy_bypass_allows_bypass() {
        assert!(decode_gate_allows_bypass(true, true, Some(false)));
    }

    #[test]
    fn decode_gate_busy_vetoes_policy_bypass() {
        assert!(!decode_gate_allows_bypass(true, true, Some(true)));
    }

    #[test]
    fn decode_gate_does_not_bypass_when_policy_declines() {
        assert!(!decode_gate_allows_bypass(false, true, Some(false)));
        assert!(!decode_gate_allows_bypass(false, true, Some(true)));
        assert!(!decode_gate_allows_bypass(false, true, None));
    }

    #[test]
    fn disabled_decode_gate_does_not_block_bypass() {
        assert!(decode_gate_allows_bypass(true, false, None));
        assert!(decode_gate_allows_bypass(true, false, Some(true)));
    }

    #[test]
    fn configured_decode_gate_signal_unavailable_vetoes_bypass() {
        assert!(!decode_gate_allows_bypass(true, true, None));
    }
}
