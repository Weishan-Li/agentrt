# Contributing

This is a single-maintainer project run with the same workflow as team work, so the history doubles as evidence of process.

## Workflow

1. Every piece of work starts as an issue, assigned to a milestone (M0–M6) and labelled.
2. Work happens on a short-lived branch, merged into `main` through a pull request that closes the issue.
3. CI (unit tests on Ubuntu and Windows) must pass before merging.

## Branch names

`<type>/<milestone>-<short-description>`, lowercase, words joined by hyphens:

```
feat/m1-tool-registry
fix/m1-timeout-orphan-process
docs/m6-ablation-report
```

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/): `<type>(<area>): <summary>`, imperative mood, at most 72 characters in the summary line.

```
feat(tools): add registry with schema validation
fix(sandbox): kill the whole process tree on timeout
test(evals): add fault-injection cases for 429 responses
```

Types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci`, `exp` (an experiment or eval run).
Areas match the `area/*` labels below.

## Labels

| Group | Labels | Meaning |
| --- | --- | --- |
| `type/` | `feature`, `bug`, `docs`, `test`, `refactor`, `chore`, `experiment` | What kind of work |
| `area/` | `runtime`, `tools`, `context`, `memory`, `policy`, `validation`, `sandbox`, `observability`, `evals`, `api` | Which module of `agentrt` |
| `priority/` | `p0`, `p1`, `p2` | p0 blocks the current milestone gate; p1 is needed for the milestone; p2 is nice to have |
| `status/` | `blocked`, `needs-decision` | Waiting on something outside the issue |

Every issue gets exactly one `type/` and one `priority/` label, and at least one `area/` label when it touches code.

## Milestones

M0–M6 follow the project plan; each milestone has a gate written in its description and is closed only when the gate is met.

## Repository naming

Repositories in this portfolio use lowercase names with hyphens. A repository that ships a Python package is named after the package (`agentrt`).
