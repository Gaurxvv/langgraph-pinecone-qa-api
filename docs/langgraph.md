# LangGraph map

Defined in `app/graph.py`, built with `StateGraph`.

```
              START
                |
                v
        +---------------+
        |   retrieve    |  query Pinecone top-k for the current search_query
        +---------------+
                |
                v
        +---------------+
        |    grade      |  LLM judges: are these chunks sufficient? (+1 step_count)
        +---------------+
                |
        (conditional edge: route_after_grade)
                |
   +------------+------------+-------------------+
   | sufficient | insufficient, retries left      | insufficient, step_count >= MAX_RETRY_STEPS
   v            v                                 v
+----------+  +-----------+                  +----------------+
| generate |  |  rewrite  |--> back to retrieve|  cannot_answer |
+----------+  +-----------+                  +----------------+
   |                                               |
   v                                               v
  END                                             END
```

## Nodes

| Node | What it does |
|---|---|
| `retrieve` | Embeds `search_query` (falls back to the original `question` on the first pass) and queries Pinecone for the top `TOP_K` chunks. |
| `grade` | Asks the chat model whether the retrieved chunks actually contain the answer. Returns `sufficient` / `insufficient`, and increments `step_count`. |
| `rewrite` | Only reached when grading fails and retries remain. Asks the model to rewrite the question for better recall (synonyms/keywords), then loops back to `retrieve`. |
| `generate` | Only reached when grading succeeds. Answers strictly from the retrieved chunk text and returns `{answer, citations}`. Citations are filtered against the actual retrieved chunk ids so the model can't cite something it wasn't given. |
| `cannot_answer` | Reached once `step_count` hits `MAX_RETRY_STEPS` without a sufficient grade. Returns a fixed "I cannot find this in the provided documents." with no citations. |

## The branch

`route_after_grade` (registered via `add_conditional_edges`) is the single decision point:

```python
def route_after_grade(state):
    if state["grade"] == "sufficient":
        return "generate"
    if state["step_count"] < MAX_RETRY_STEPS:
        return "rewrite"
    return "cannot_answer"
```

## The loop / max-step guard

`retrieve -> grade -> rewrite -> retrieve -> ...` can repeat, but `grade` increments `step_count` on every pass, and `route_after_grade` forces the graph to `cannot_answer` once `step_count >= MAX_RETRY_STEPS` (default 3, set via env var). The graph can never spin forever.

## State

```python
class AskState(TypedDict, total=False):
    question: str
    search_query: str          # set by rewrite; retrieve falls back to `question` if unset
    retrieved: list[dict]       # [{id, score, source, chunk_index, text}, ...]
    grade: Literal["sufficient", "insufficient"]
    step_count: int
    answer: str
    citations: list[dict]
    trace: list[str]            # human-readable log of what each node did, returned to the API caller
```
