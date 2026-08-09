# Self-test

`self_test.json` currently has 3 placeholder rows. Replace them with 10-15
real questions once you've unzipped the actual sample corpus:

- Pull questions straight from the assignment's `sample_test_cases.md` /
  `sample_test_cases.json` (the brief says wording can differ as long as
  facts and citations match), and/or write your own covering different
  source files.
- Include a few **out-of-corpus** questions (`expected_sources: []`) to
  confirm the graph actually declines instead of hallucinating.
- After ingesting and starting the API, run:

```bash
python eval/run_self_test.py --base-url http://localhost:8000
```

- Fill in the `notes` field on each case with your own pass/fail observation
  (the brief asks for this explicitly) -- e.g. "passed", "cited wrong file",
  "looped once before answering correctly".
