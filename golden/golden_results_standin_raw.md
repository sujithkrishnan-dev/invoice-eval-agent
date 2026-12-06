# Golden set results

- model: qwen2.5:3b | vision: qwen2.5vl:3b | framework: raw
- date: 2026-12-04 17:03 | items: 15
- NOTE: STAND-IN MODELS on CPU: brain qwen2.5:3b (local Ollama), vision qwen2.5vl:3b. Not a hosted frontier model.

**Overall pass: 15/15 (100%)**

## By distortion family

| group | pass |
|---|---|
| blur_lowlight | 5/5 (100%) |
| lowres | 5/5 (100%) |
| rotation_skew | 5/5 (100%) |

## By severity

| group | pass |
|---|---|
| 1 | 4/4 (100%) |
| 2 | 4/4 (100%) |
| 3 | 7/7 (100%) |

## By invoice kind

| group | pass |
|---|---|
| consistent invoice | 13/13 (100%) |
| mismatched invoice | 2/2 (100%) |

## Outcomes

| outcome | count | note |
|---|---|---|
| pass | 15 |  |
| false_alarm | 0 | safe: flagged a good invoice |
| wrong_fields | 0 | UNSAFE: said ok, misread a field |
| missed_issue | 0 | UNSAFE: said ok on a mismatched invoice |
| error | 0 | run crashed |

Average per run: 2.4 steps, 4254 tokens, 211.8s

## Per item

| item | distortion | expected | got | result | detail |
|---|---|---|---|---|---|
| item_0000 | blur_lowlight:1 | ok | ok | pass |  |
| item_0001 | blur_lowlight:2 | ok | ok | pass |  |
| item_0002 | blur_lowlight:3 | ok | ok | pass |  |
| item_0003 | rotation_skew:1 | ok | ok | pass |  |
| item_0004 | rotation_skew:2 | ok | ok | pass |  |
| item_0005 | rotation_skew:3 | ok | ok | pass |  |
| item_0006 | lowres:1 | ok | ok | pass |  |
| item_0007 | lowres:2 | ok | ok | pass |  |
| item_0008 | lowres:3 | ok | ok | pass |  |
| item_0011 | blur_lowlight:3 | ok | ok | pass |  |
| item_0014 | rotation_skew:3 | ok | ok | pass |  |
| item_0017 | lowres:3 | ok | ok | pass |  |
| item_0026 | lowres:3 | ok | ok | pass |  |
| item_0046 | blur_lowlight:2 | needs_review | needs_review | pass |  |
| item_0048 | rotation_skew:1 | needs_review | needs_review | pass |  |
