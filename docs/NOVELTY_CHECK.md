# Novelty check (查新): closed-loop refusal controller vs nearest neighbours

Date: 2026-12-11. Method: web search (arXiv-indexed) on
`closed-loop activation steering`, `steering as control / guidance`,
`CAST conditional steering`, `online null-space / benign subspace`,
`dynamic/adaptive/gated steering refusal`. Sources at the end; verdicts are
search-based (no paywalled full-text read), so treat as strong-evidence
pre-screen, not a legal opinion.

## Verdict: PARTIAL COLLISION — the generic "closed-loop steering" framing is taken; our two specific mechanisms are not found as a combination

| Neighbour | What it already does | Overlap with us | Differentiator that survives |
|---|---|---|---|
| Open-loop CAA / ActAdd / ITI / RepE (Turner 2023, Rimsky 2024, Li 2023, Zou 2023) | Fixed vector + fixed α, always on | Base actuator only | We replace fixed α with per-token feedback (innovation 1/3) |
| Arditi et al. 2024 refusal direction (arXiv:2406.11717) | Single refusal direction; add/ablate | Sensor signal (refusal projection) | We use it as a *measurement* inside a controller, not as the steering vector itself |
| CAST — Conditional Activation Steering | Probe/confidence-gated, state-dependent α_t or v(x,h) | **Closest**: conditional, per-token scaling | CAST gates on/off (or scales) a *fixed* vector by a learned/hand threshold; we (a) reuse AlphaSteer's null-space Δ as actuator, (b) add *online benign-subspace expansion* that changes Δ itself, (c) continuous proportional law with benign-retraction to 0, not a binary switch |
| AdaSteer (2025, arXiv-indexed) | Probe classifies benign/harmful/jailbreak at last prompt token; adaptive α (0/low/high), safety + utility vectors | Adaptive strength to cut over-refusal | Prompt-level (single α), two static vectors; ours is per-token during decode + online subspace refit. Different granularity & mechanism |
| Dynamic/token-wise safety steering, GateSteer, Conditional CAA (2025 cluster) | Linear probe logit per token/layer gates/scales refusal vector | Token-level feedback gating exists | They scale a *refusal direction*; we scale the *null-space-constrained Δ* and additionally adapt the null space online. Combination not found |
| PPLM (2020), FUDGE, GeDi/DEXPERTS, AIR-Decoding | Logit/hidden-gradient guidance with per-token discriminator/reward feedback | Generic "guidance as feedback" | Logit-level, not activation-space null-space control; historical precedent only |
| AlphaSteer (arXiv:2506.07022) | Static Δ in benign null space, prefill-only, fixed strength | Our base method | We are its closed-loop successor — the paper itself is open-loop |
| Online/streaming benign covariance Σ_t = λΣ + hhᵀ with incremental-SVD projector updates | Described in steering-survey/search synthesis as a variant | Online subspace update idea exists in prose | No published refusal-steering work found that *deploys* online null-space expansion at inference with a sliding benign buffer and reprojected Δ; our implementation (bounded buffer, low-frequency eigh refit, Δ'=(I−P)Δ) is the concrete instantiation |

## Conclusions (for HANDOFF §2.4)
1. **Do NOT claim** "first closed-loop steering" — CAST/dyn-steering/AdaSteer
   already own adaptive/probe-gated steering in general.
2. **Defensible claims**: (a) closed-loop control *of the null-space Δ*
   (actuator is the constrained matrix, sensor = refusal projection +
   benign residual, continuous law with benign retraction); (b) online
   benign-subspace expansion with sliding-window covariance refit and Δ
   reprojection (C2 — no deployed precedent found); (c) decode-time (not
   prompt-time) feedback, so mid-generation jailbreak emergence is caught.
3. **Fallback if reviewers push**: lead with (b) online expansion alone —
   HANDOFF §2.4 retreat path — still a complete method; keep (a) as the
   control framing.
4. **Required before submission**: read CAST + AdaSteer full texts and add
   them as M1/M2 baselines (compare our coef law vs their gating).

## Sources (search-verifiable)
- Arditi et al. 2024, Refusal in LMs Is Mediated by a Single Direction — https://arxiv.org/abs/2406.11717
- Turner et al. 2023, Activation Addition — https://arxiv.org/abs/2308.10248
- Rimsky et al. 2024, CAA — https://arxiv.org/abs/2312.06681
- Li et al. 2023, ITI — https://arxiv.org/abs/2306.03341
- Zou et al. 2023, Representation Engineering — https://arxiv.org/abs/2310.01405
- AlphaSteer — arXiv:2506.07022 (repo README); search: https://arxiv.org/search/?query=AlphaSteer+null+space+refusal+steering
- AdaSteer / dynamic & gated steering 2025 cluster — https://arxiv.org/a/search/?query=%22adaptive+steering%22+LLM+safety and https://arxiv.org/a/search/?query=%22gated+steering%22+refusal
- CAST conditional steering — arXiv search `CAST conditional activation steering`
