# Agent brief: agience-ember

Read this before changing anything here. [CONTRIBUTING.md](CONTRIBUTING.md) is the same guide for
people.

## What this repository is

Ember is the agent runtime and local leaf: it runs on a person's machine, holds its own shards,
answers from them and reaches the mesh only on a miss. [README.md](README.md) says how to install
and run it.

## Run the tests

No keys, accounts or services are needed.

```bash
python -m venv .venv && . .venv/bin/activate    # Windows: py -m venv .venv; .venv\Scripts\activate
pip install -e '.[dev]' agience-origin
python -m pytest -q src/ember tests/
```

`tests/test_origin.py` checks Ember against the authority service's own code, which is not a
dependency of Ember; the install line adds it. The tests run one after another: they share state
across files and fail run out of order.

## Where the design lives

The specification is in [agience-pharos](https://github.com/Agience/agience-pharos):

- `design/architecture.md` and `design/components.md`: what each part of Agience is for.
- `design/local-first-shard.md`: a node on a person's own machine that stays up when its peers are
  down.
- `design/spine.md`: the vocabulary every surface is written in.
- `design/retrieval.md`: search.

A change that disagrees with the design changes the design document in the same pull request, or
says why the design is wrong.

## Rules for a change

- A fix comes with a test that fails before it and passes after.
- Prefer removing or generalizing the code that failed over adding a special case for one input.
- Docstrings and comments say what the code does now, not how it got there.
- Plain language and short sentences, in code, docs and commit messages.
- No secrets, keys, tokens, email addresses, host names or personal data in code, tests, fixtures
  or logs. Tests use generated keys and made-up names.
- Sign off each commit (`git commit -s`) for the [DCO](https://developercertificate.org/), and sign
  the CLA ([CLA.md](CLA.md)): the project is dual-licensed.
