# Training Alignment: Metal Kernel Proposals

This document records the harness workarounds used by `metal-xray` for local
Inkling-2-Mini proposal models, and the training-side changes that would remove
the need for each workaround. The workarounds stay in the harness as defensive
checks for any model; the goal is for the trained adapter to satisfy them
directly.

## Observed failures and root causes

The Round 4/6 adapters emit complete `metal` functions and are usable, but the
first r6 t=3 batch compiled only 1 of 10 candidates. The failures were all
translation-unit conventions, not algorithm errors:

| failure | compiler error | root cause |
|---|---|---|
| `bfloat16` spelling | `reference to 'bfloat16' is ambiguous` | MLX headers expose both `bfloat` and a reserved `__Reserved_Name__Do_not_use_bfloat16`; the adapter used the C++ spelling. |
| unqualified pointers | `pointer type must have an explicit address space qualifier` | emitted `float*` / `T*` without `device`, `threadgroup`, `constant`, or `thread`, including cast pointees. |
| template type hardcoding | `invalid operands to binary expression ('const device half' and 'bfloat')`, `assigning to 'half' from incompatible type 'bfloat'` | the target is `template <typename T>` with both `half` and `bfloat` instantiations; the adapter wrote `half`/`bfloat`/`half4`/`bfloat4` inside the body. |
| wrong vector constructor | `no matching constructor for initialization of 'bfloat4'` | constructed a vector from the wrong element type. |
| `vector` template | `no template named 'vector'` | used `vector<T,4>`; MLX uses `vec<T,N>`. |
| invented atomics | `use of undeclared identifier 'atomic_fetch_add'` | introduced atomics not included or used by the target kernel. |
| repeated entrypoint/interface | `entrypoint/interface declarations are not permitted` | redeclared the kernel entrypoint or added an interface block instead of one replacement function. |

Measured effect of the prompt guards: the same r6 t=3 model went from
**1/10 compiled** to **10/10 compiled** and **8/10 ranked** in the next batch.

## Workarounds currently in the harness

`src/metal_xray/optimization_prompts.py` (`_SYSTEM` and the user contract)
enforces:

- complete replacement function in one `metal` fence, comments allowed;
- never spell the MLX bf16 scalar type as `bfloat16`; use `T` or `bfloat`, and
  `bfloat4` only for vectors;
- every pointer declaration and cast pointee carries an address space;
- template bodies use `T` and `vec<T, 4>`, never `half`, `bfloat`, `half4`, or
  `bfloat4` literals or constructors;
- no includes, pragmas, helper declarations, launch-geometry changes, or
  identifier invention.

The harness also strips comments lexer-safely before lexical checks, extracts
the complete function from the fence, and uses a one-shot prefilled rescue when
generation hits the token limit.

## Required training-side changes

1. **Use the real MLX translation unit in the corpus.** Include the actual
   `mlx/backend/metal/kernels` headers (`utils.h`, `bf16.h`, `rms_norm.metal`)
   so the adapter sees the `bfloat` alias and the reserved-name ambiguity it
   must avoid. Synthetic snippets without those headers teach the wrong
   spelling.
2. **Reward compilation of every instantiation.** Validate candidates against
   both `half` and `bfloat` template instantiations (and both vector widths used
   by the kernel), not one chosen dtype. Hardcoded types then fail during
   training instead of at inference.
3. **Add convention examples, not just constraints.** Positive examples of
   `vec<T, 4>`, `const device T*`, `reinterpret_cast<const device bfloat4*>`,
   and SIMD reductions; negative examples of `bfloat16`, `vector<...>`,
   `atomic_*`, repeated entrypoint/interface declarations, unqualified pointers,
   and hardcoded `half`.
4. **Keep the compact two-turn format.** The adapter was trained on
   ≤3,500-token prompts at t=9 and ≤4,400 at t=6; the harness keeps the current
   best function, a 6-line AIR digest plus `Bottleneck:`/`Directive:`, and a
   one-line tried-history summary. Do not train on append-only histories.
5. **Keep reasoning effort low.** Without `reasoning_effort: "low"` the model
   spends 6k–12k tokens in ` thinking` and truncates before the code fence. Train
   and evaluate with the same reasoning budget the harness uses.
6. **Comments are allowed.** The adapter naturally writes `//` comments; reject
   them only after lexer-safe stripping, never as a candidate failure.

## Acceptance checklist for a retrained adapter

- [ ] 10/10 candidates compile in the first batch on the rms_norm target.
- [ ] Candidates compile under both `half` and `bfloat` instantiations.
- [ ] No `bfloat16` identifier or unqualified pointer survives compilation.
- [ ] The AIR digest's `Bottleneck:`/`Directive:` lines are followed by a
      concrete rewrite (vectorized loads, SIMD reduction, or tiling).
- [ ] Prompt tokens stay within the calibrated budget; generation finishes
      without `finish_reason == "length"` for at least 8/10 candidates.
- [ ] Screening produces ranked speedups, not only compiled candidates.

## Reproduction

The harness workarounds and their regressions live in:

- `src/metal_xray/optimization_prompts.py`
- `tests/test_optimization_prompts.py`
- `src/metal_xray/engine_benchmark.py` (served model binding, robust gates)
- `src/metal_xray/optimization_coordinator.py` (finalization model binding)

The observed batches are under the campaign evidence directories:
`fullB/runB5mlx` (r4 t=9) and `fullC/run3` (r6 t=3).
