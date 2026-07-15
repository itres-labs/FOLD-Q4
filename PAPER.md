# FOLD-Q4: Physical Expert-Pool Consolidation for DeepSeek-V4-Flash GGUF on `llama.cpp` and ROCm

## Abstract

Sparse Mixture-of-Experts models activate only a few experts for each token, but deployment still requires storing every expert. ConMoE reframes post-training MoE compression as expert-pool consolidation: retain a smaller set of pretrained experts, preserve the original router interface, and deterministically reassign every original expert slot to a retained prototype. FOLD-Q4 takes this principle and turns it into a physically compact, executable DeepSeek-V4-Flash GGUF for `llama.cpp` on ROCm. It introduces a layer-local prototype selector based on calibration activation signatures, routing utility, and router-vector distance; copies only retained quantized expert slices; adds a logical-to-physical runtime map; corrects duplicate physical expert routes in the HIP `MUL_MAT_ID` helper; and adds a selective workaround for unsafe DSV4 HIP graph replay. In the demonstrated configuration, each of 43 MoE layers retains 192 of 256 routed experts, while the original top-6 router remains unchanged. The resulting artifact occupies about 110.17 GiB and has generated coherent text on a 128 GB Ryzen AI Max+ 395 system. The current evidence establishes feasibility and preliminary quality, not parity with the untouched Q4 model or a new state-of-the-art result.

## 1. The problem

DeepSeek-V4-Flash has 43 hidden layers, 256 routed experts, one shared expert, and top-6 expert selection per token. Sparse routing limits active computation, but all 256 routed experts in every layer normally remain present in storage. A large Q4 GGUF can therefore exceed the capacity of a 128 GB machine even though only six routed experts are used for each token.

The practical goal was:

> Make the existing quantized model physically fit and run locally, while preserving its router and as much pretrained behavior as possible, without training or merging weights.

This is not conventional expert pruning because deleted logical slots do not disappear from the router. Instead, they are represented by retained experts.

## 2. What ConMoE contributes

ConMoE, by Yao et al., defines an MoE compressed representation as two separate objects:

1. A reduced pool of retained pretrained experts, called prototypes.
2. A deterministic map from every original router-facing expert slot to one retained prototype.

The router stays unchanged. When it chooses an original expert, the call is redirected through the map. ConMoE uses calibration-based contribution and replaceability signals to select prototypes. Its default method does not update, average, or fuse expert weights, and it needs no post-compression fine-tuning. The method can select prototypes inside a single layer or from bounded groups of nearby layers.

ConMoE also makes an important accounting distinction. Its paper reports a **logical** routed-expert reduction. For ordinary evaluation frameworks, it materializes an architecture-compatible checkpoint by copying prototype weights back into all original slots. The paper explicitly notes that real storage savings require a shared-prototype checkpoint or a suitable runtime.

FOLD-Q4 adopts this central formulation. It should therefore be described as a ConMoE-inspired adaptation and physical systems implementation, not as an independent discovery of prototype reassignment.

## 3. FOLD-Q4: The main difference

ConMoE proposes and evaluates expert reassignment as a general compression method; FOLD-Q4 changes how representatives are selected and implements the missing physical GGUF/runtime path needed to make a specific 155 GB-class DeepSeek-V4-Flash Q4 artifact fit and run on a 128 GB ROCm APU.

## 4. ConMoE and FOLD-Q4 side by side

| Question | ConMoE | FOLD-Q4 |
|---|---|---|
| Core abstraction | Retained prototypes plus deterministic reassignment | The same abstraction |
| Prototype signal | Routing-conditioned contribution plus parameter-space replaceability | Domain routing utility plus log mean-square activation signatures and Q4 router-vector distance |
| Selection | Score experts, retain top candidates, then assign to nearest prototypes | Joint greedy weighted-medoid coverage; each new prototype is chosen for the global reduction in reassignment cost |
| Scope | Layer-local or bounded cross-layer scopes | Strictly layer-local in the current implementation |
| Budget | Fixed reduction, with adaptive variants studied | Uniform 192/256 by default; optional experimental non-uniform allocation across layers, but no cross-layer prototype reuse |
| Duplicate selected routes | Routing weights for the same prototype are aggregated | Logical routes are currently retained and evaluated separately, then summed; equivalent in ideal arithmetic but computationally redundant |
| Weight modification | None in the default method | None; retained quantized expert bytes are copied directly |
| Evaluation checkpoint | Full-shape materialization for framework compatibility; logical savings reported | Physically thinned GGUF with only retained expert slices |
| Runtime | A shared-prototype checkpoint/runtime is identified as necessary for physical savings | Adds the `llama.cpp` map, variable expert tensor dimensions, HIP duplicate-route correction, and DSV4 graph workaround |
| Primary evidence | Standard task suites across Qwen3, DeepSeekMoE-16B, and OLMoE | Feasibility on DeepSeek-V4-Flash GGUF/ROCm, local PPL gates, and coherent generation; standard task validation remains open |

The most important novelty claim is therefore a **systems and adaptation contribution**, plus a different selection heuristic. It is not the underlying idea of deterministic prototype reassignment.

## 5. FOLD-Q4 method

### 5.1 Inputs

The workflow uses two quantized forms of the same model for different purposes:

- An unfolded IQ3 GGUF supplies calibration measurements and a complete runtime reference.
- The untouched full Q4 GGUF shards supply every tensor byte used by the final compact artifact.

FOLD does not convert IQ3 weights into Q4. The final model is made from Q4 tensors. IQ3 is a less memory-demanding instrument for selecting and validating the reassignment before committing to a very large physical write.

### 5.2 Calibration signatures

For each domain and MoE layer, `llama-imatrix` records second-moment sums and observation counts at routed down-expert inputs. For expert (i), FOLD-Q4 forms a log-scaled mean-square activation signature:

$$
s_i = \log\left(1 + \frac{\text{sum2}_i}{\max(\text{count}_i,1)}\right).
$$

The signature is a vector, not one scalar. Cosine distance between signatures estimates whether experts receive similar internal activation patterns on the calibration text.

FOLD-Q4 also reads the quantized router matrix from the Q4 source, dequantizes its expert rows, and measures cosine distance between router vectors. For each layer, the combined distance is:

$$
D(i,j) = (1-\lambda)D_{activation}(i,j) + \lambda D_{router}(i,j),
$$

with `router_weight` $\lambda=0.35$ by default.

This differs materially from ConMoE's normalized distance between expert projection parameters. FOLD-Q4 uses observed activation structure plus router geometry because those signals were directly available through the GGUF/`llama.cpp` workflow.

### 5.3 Domain-aware utility

Routing counts are normalized independently for every calibration domain. The utility of expert (i) combines average use with peak domain-specific use:

$$
u_i \propto 0.5\,\operatorname{mean}_d f_{d,i} + 0.5\,\operatorname{max}_d f_{d,i}.
$$

This avoids selecting only experts that dominate a large general corpus while ignoring specialists important to code, mathematics, or Spanish. By default, the most used experts in each domain are also pinned before greedy selection.

### 5.4 Joint prototype selection

For a selected prototype set $S$, FOLD-Q4 minimizes the weighted representation objective:

$$
J(S) = \sum_i u_i \min_{j\in S}D(i,j).
$$

Starting with pinned experts, it repeatedly adds the candidate that produces the smallest new value of $J$. This is a greedy weighted-medoid or facility-location procedure. It chooses representatives jointly: a candidate has little value if already-selected experts cover the same region.

After 192 prototypes are selected, every original logical expert maps to its nearest retained prototype. Retained experts map to themselves.

The proven artifact uses the same budget in every layer. The script also contains an experimental adaptive mode: it starts at a minimum per-layer budget, then assigns remaining slots to layers with the largest marginal objective improvement. This still keeps prototypes layer-local.

### 5.5 Three maps, three questions

FOLD-Q4 writes three maps:

- **Identity:** 256 logical IDs map to the same 256 physical IDs. This tests whether the patched graph and map machinery are neutral.
- **Semantic:** 256 logical IDs map to the selected original expert IDs while the IQ3 still contains all 256 tensors. This isolates substitution quality from file conversion.
- **Compact:** 256 logical IDs map to dense physical slots `0..191` in the thinned Q4 tensors.

This separation was essential. Without it, a bad result could come from the selection method, the physical copier, the map shape, or the GPU backend, and those causes would be difficult to distinguish.

### 5.6 Physical Q4 materialization

The compact writer preserves metadata and copies all non-routed tensors from the original Q4 shards. For the three routed expert tensors in every layer—gate, up, and down—it copies only the outer-axis slices belonging to selected experts. Quantized bytes are copied directly; selected experts are not dequantized and requantized.

The runtime map is stored separately. This keeps the source GGUF untouched and makes the mapping explicit, inspectable, and replaceable.

## 6. Runtime engineering

### 6.1 Logical and physical IDs

The patch teaches the DeepSeek-V4 model loader that the router can have 256 logical experts while expert tensors contain fewer physical slots. It validates the map dimensions and every mapped ID at load time. During graph construction, logical IDs are still used to gather routing probabilities; a contiguous, flattened lookup translates only the IDs sent to expert matrix operations.

Two early correctness bugs were fixed here:

- Passing a three-dimensional selected-expert tensor directly to `GET_ROWS` violated its shape requirements.
- Reshaping a non-contiguous view caused a contiguity assertion.

The final path first creates a contiguous one-dimensional ID tensor, performs the lookup, then restores the required shape.

### 6.2 Duplicate physical expert IDs

DeepSeek-V4 routes each token to six logical experts. After folding, two or more of those logical IDs can map to the same physical expert. The original HIP `mm_ids_helper` implicitly kept at most one match for each token/expert pair. Duplicate routes left inconsistent compact indices and could cause illegal memory access.

The correction enumerates every logical route, including duplicates, and builds paired source/destination indices for all of them. This preserves correctness in the tested path.

Unlike ConMoE's consolidated operator, the current runtime does not first add routing weights for duplicate prototypes. It computes repeated routes separately and lets the normal weighted reduction sum them. With deterministic expert functions this is mathematically equivalent apart from floating-point ordering, but it misses a possible compute optimization. Coalescing duplicate routes is useful future work.

### 6.3 HIP graph replay

Corrupted decode was observed with HIP graph replay on the tested `gfx1151` system. The same behavior occurred on the untouched IQ3 model with no FOLD map, which separates this problem from expert consolidation. Globally disabling graphs restored coherent output, but discarded every safe graph opportunity.

The included workaround adds graph compatibility controls for selected operations and DSV4-named nodes. The proven command sets:

```bash
GGML_CUDA_GRAPH_DISABLE_DSV4=1
```

Despite the historical `CUDA` name in the environment variable, it controls the common CUDA/HIP backend code. Graphs remain globally enabled; DSV4 graph candidates are rejected. This is a selective workaround, not a root-cause fix. The exact unsafe operation or graph-update condition remains unidentified.

### 6.4 Memory and execution settings

The 110.17 GiB artifact leaves limited room on a 128 GB unified-memory machine for KV cache, graph buffers, and temporary allocations. The demonstrated execution therefore uses:

```bash
GGML_CUDA_ENABLE_UNIFIED_MEMORY=1
```

and `--no-mmap`, full GPU offload, Flash Attention, a 32,000-token context, batch 2,048, and micro-batch 512. Local `ngram-mod` speculation raised observed interactive generation to roughly 9 tokens/s in one demonstration. That figure is not a controlled model-to-model benchmark.

## 7. Reproducibility and quality protocol

The current pipeline uses staged gates:

1. **Repository gate:** verify the exact base or a descendant fork and apply the ordered patch series.
2. **Preflight gate:** inspect GGUF architecture, shard completeness, tensor layout, independent corpora, settings, and disk capacity.
3. **Identity gate:** compare unfolded IQ3 with and without an identity map using PPL and speed.
4. **Semantic gate:** compare unfolded IQ3 with its 256-to-192 semantic map across independent domains.
5. **Physical gate:** create the compact Q4 only after semantic success.
6. **Final gate:** compare compact-model PPL with the validated semantic IQ3 path, allowing at most a configurable 10% worst-domain increase by default, then complete a deterministic smoke generation without fatal runtime markers.
7. **Evidence capture:** hash outputs, maps, corpora, patches, and script, and record all settings and logs.

The state fingerprint prevents a resumed run from silently combining measurements made with different patches or source code.

Perplexity is a sensitive regression signal, but local PPL is not a complete capability evaluation. The deterministic generation proves that the compact artifact loads and runs through decode. Its log still needs human inspection. `llama-bench` measures throughput only.

The final 10% threshold is deliberately loose because it compares different quantizations. It is a corruption detector for the physical artifact, not evidence that IQ3 and Q4 should have equal PPL.

## 8. Evidence obtained so far

### 8.1 Functional result

The uniform 192-expert FOLD-Q4 was written as four shards totaling approximately 110.17 GiB. It loaded on the tested 128 GB APU using unified memory and generated coherent long-form text with a 32,000-token context, `-b 2048`, `-ub 512`, Flash Attention, selective DSV4 graph rejection, and optional `ngram-mod` speculation.

This is the strongest established result: a Q4-class DeepSeek-V4-Flash artifact that did not fit in its original form was physically reduced and made operational on the target machine without retraining.

### 8.2 Historical semantic measurements

During development, the semantic map was measured on local corpora as follows:

| Domain | IQ3 PPL | IQ3 with semantic map | Change |
|---|---:|---:|---:|
| General | 3.3074 | 3.3259 | +0.559% |
| Code | 2.2535 | 2.2655 | +0.533% |
| Mathematics | 2.4744 | 2.4906 | +0.655% |
| Spanish | 3.3977 | 3.3386 | -1.739% |

The identity map reproduced general PPL at 3.3074 in that run. A final compact general PPL of 3.1385 was also observed, but its reported uncertainty was large enough that it cannot establish an improvement.

These values are encouraging, not conclusive. Development involved resumable stages and runtime changes, so the original report was not a single clean end-to-end run. The script in this repository specifically prevents that mixing. The numbers above should be treated as historical observations until reproduced from a fresh work directory with archived corpus hashes.

### 8.3 Performance observations

Safe development runs were around 8.8 tokens/s for unfolded IQ3 and 8.3 tokens/s for FOLD-Q4. The latest interactive FOLD configuration with Flash Attention and local n-gram speculation reached roughly 9 tokens/s. These values came from different execution modes and are not a controlled claim that FOLD is faster or slower than IQ3.

FOLD primarily reduces storage. It does not reduce the router's top-6 route count, and duplicate physical routes are not yet coalesced. A storage win should not be described as a compute win.

## 9. What FOLD-Q4 contributes

The defensible contributions are:

1. **A DeepSeek-V4-specific selection variant.** FOLD-Q4 combines domain-aware routing utility, activation-signature similarity, router geometry, and joint greedy medoid coverage.
2. **Physical GGUF consolidation.** It creates genuinely smaller quantized expert tensors while preserving selected expert bytes and every non-routed tensor.
3. **A `llama.cpp` logical-to-physical runtime.** The original router interface remains intact while tensor expert counts can be smaller and optionally vary by layer.
4. **Correct duplicate-route execution on HIP.** Multiple logical top-k choices may safely target one physical expert in the tested `MUL_MAT_ID` path.
5. **A practical DSV4 ROCm deployment path.** Selective graph rejection and unified-memory settings make the compact model operational on the demonstrated APU.
6. **A guarded reproduction protocol.** Identity, semantic, and final physical gates isolate failure causes and prevent stale staged results from being mistaken for one clean experiment.

The work connects an algorithmic idea to a constrained consumer-hardware deployment. That connection is useful even if none of its individual components is claimed as a new general compression theory.

## 10. What it does not contribute

The following claims would currently be inaccurate:

- “FOLD invented expert prototype reassignment.” ConMoE is the direct conceptual basis.
- “FOLD is simply pruning.” Logical expert slots remain represented rather than being removed from routing.
- “The original brain is fully preserved.” Non-routed tensors and retained expert weights are preserved; omitted experts are approximated by representatives.
- “Quality loss is minimal compared with full Q4.” That matched comparison has not yet been completed.
- “FOLD reduces MoE compute by 25%.” It reduces routed-expert storage, not the number of active logical routes.
- “The ROCm graph bug is fixed.” The current solution selectively avoids an unsafe path.
- “The method is state of the art.” No matched standard evaluation supports that conclusion.
- “A coherent example proves model quality.” It proves operational generation, not broad capability retention.

## 11. Limitations and next experiments

The highest-value next steps are:

1. Run a clean end-to-end reproduction and publish its manifest and corpus hashes.
2. Compare untouched full Q4 and FOLD-Q4 under identical prompts and standard task suites on hardware capable of running both.
3. Add standard evaluations such as the task families used by ConMoE, with a preregistered metric and seed.
4. Coalesce duplicate mapped routes by summing their routing weights before expert execution, then verify numerical equivalence and speed.
5. Replace the DSV4 name-based graph exclusion with a minimized reproducer and an operation-level HIP graph fix.
6. Stress every batch, micro-batch, prefill/decode, fusion, and quantized kernel path that can receive duplicate physical IDs.
7. Compare the current activation/router medoid selector against ConMoE's original contribution-plus-parameter-distance selector at matched budgets.
8. Ablate domain pinning, router weight, calibration size, uniform versus adaptive budgets, and retained-expert counts.
9. Measure peak committed memory, page migration, prompt throughput, decode throughput, and energy—not only average token rate.

## 12. Conclusion

FOLD-Q4 does not replace ConMoE; it operationalizes and specializes its central idea. The research contribution is a joint activation-aware selector and a complete physical deployment path for a difficult model/runtime/hardware combination. The demonstrated result is meaningful: a large Q4-class DeepSeek-V4-Flash GGUF was reduced to about 110.17 GiB and made to generate coherent text on a 128 GB Ryzen AI Max+ 395 without retraining.

The honest scientific position is equally important. Current measurements support feasibility and a promising semantic approximation. They do not yet establish parity with untouched Q4, generality beyond the tested ROCm path, a compute reduction, or state-of-the-art quality. This repository is designed to make the next run clean enough to answer those questions.

## References

1. Yilun Yao, Jiaming Pan, Elsie Dai, Peizhuang Cong, Yaoming Li, and Tong Yang. [“ConMoE: Expert-Pool Consolidation via Prototype Reassignment for MoE Compression.”](https://arxiv.org/html/2605.29350v1) arXiv:2605.29350v1, 2026.
2. DeepSeek AI. [DeepSeek-V4-Flash official model configuration.](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)
3. `ggml-org/llama.cpp`. [Issue #25436: DeepSeek-V4 ROCm execution investigation.](https://github.com/ggml-org/llama.cpp/issues/25436)
4. `ggml-org/llama.cpp`. Tested source revision `e920c523e3b8a0163fe498af5bf90df35ff51d25` (build b9991).
