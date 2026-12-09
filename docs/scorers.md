# Scorers

| YAML `type` | Class | Score |
|---|---|---|
| `exact` | `ExactMatch` | 1 if output equals expected (case/whitespace-insensitive by default; expected may be a list) |
| `contains` | `Contains` | share of required substrings found (`mode: any` for at-least-one) |
| `numeric` | `NumericTolerance` | 1 if the last number in the output is within `abs_tol` / `rel_tol` |
| `regex` | `Regex` | 1 if the pattern matches (`negate: true` for "must not match") |
| `json_schema` | `JSONSchema` | 1 if the output is JSON (fences tolerated) that validates |
| `similarity` | `EmbeddingSimilarity` | cosine similarity to expected; offline hashing embedder by default, any OpenAI-compatible `/embeddings` endpoint optionally |
| `llm_judge` | `LLMJudge` | rubric from YAML, structured output `{reasoning, score}`, normalized to [0, 1]; several judges with majority vote |
| `pairwise` | `PairwiseScorer` | judge picks the better of output vs. reference; asked in both orders, and a disagreement counts as a tie (removes position bias) |
| `custom` | `@scorer` | any Python function |

```python
from evalkit.scorers import scorer

@scorer
def short_enough(output):
    return len(output) < 280
```

A rubric ([examples/rubrics/correctness.yaml](https://github.com/KristianMeier/evalkit/blob/main/examples/rubrics/correctness.yaml)) and several judges:

```yaml
scorers:
  - type: llm_judge
    rubric: rubrics/correctness.yaml     # name, criteria, scale [1, 5] or binary, reference: required|optional|none
    judges:
      - {provider: anthropic, model: claude-opus-5-5}
      - {provider: openai-compat, model: my-model, client: {base_url: "http://localhost:8080/v1"}}
```

LLM providers: `anthropic` (official SDK, `pip install "evalkit-ci[anthropic]"`), `openai-compat` (any chat-completions endpoint, e.g. a local gateway) and `fake` (for tests). API keys come from `.env` (see [.env.example](https://github.com/KristianMeier/evalkit/blob/main/.env.example)).
