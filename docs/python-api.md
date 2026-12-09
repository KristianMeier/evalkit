# Python API

```python
from evalkit import evaluate
from evalkit.scorers import ExactMatch

result = evaluate(my_function, "data.jsonl", [ExactMatch()], name="baseline")
print(result.values("exact"))
```
