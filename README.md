# OpenSwarm

A small agent swarm that runs on [OpenRouter](https://openrouter.ai)'s free models. One Python file, nothing to install.

[![tests](https://github.com/ctclostio/OpenSwarm/actions/workflows/test.yml/badge.svg)](https://github.com/ctclostio/OpenSwarm/actions/workflows/test.yml)

One planner call splits your task, up to 40 workers run in parallel, and one merge call combines their answers.

```
task -> planner -> worker 1 ... worker N -> merger -> answer
```

## Start

You need Python 3.9 or later and a free [OpenRouter API key](https://openrouter.ai/settings/keys). On Linux and macOS, type `python3` instead of `python`.

```sh
git clone https://github.com/ctclostio/OpenSwarm
cd OpenSwarm
python swarm.py run "Compare SQLite, DuckDB and Postgres for a small analytics app" --workers 4
```

It asks for your key each time. To skip that, set the `OPENROUTER_API_KEY` environment variable.

## Commands

| Command | What it does |
|---|---|
| `python swarm.py run "task"` | Split a task between workers and merge the results |
| `python swarm.py run "task" --files "src/**/*.py"` | Split files between the workers instead; no planner call |
| `python swarm.py review OWNER/REPO` | Review one or more public GitHub projects for bugs |
| `python swarm.py models` | List the free models available now (no key needed) |
| `python swarm.py quota` | Show how many free calls you have left today |

Options for `run` and `review`:

| Option | Default | |
|---|---|---|
| `--workers` | 6 | 1 to 40 |
| `--worker-model`, `--lead-model` | built-in lists | Free model to use; repeat it to add fallbacks |
| `--max-tokens` | 16000 | Per worker reply, including the model's thinking |
| `--max-calls` | 3 times the minimum | Hard cap on calls, retries included |
| `--out` | `runs` | Folder for results |

Each run saves a `.md` file with the answer and a `.json` file with every worker's output. The exit code is 0 only if every worker and the merge succeeded.

## Cost and limits

OpenSwarm is built to cost nothing:

- It refuses any model that is not free.
- Every request sets a maximum price of 0 and turns off OpenRouter's paid web search.
- It stops if a reply reports a cost.

A run uses `workers + 2` calls, or `workers + 1` for `--files` and for each reviewed project, plus retries. OpenRouter allows 20 free calls a minute, and 50 a day, or 1,000 a day once you have bought at least $10 in credits ([current limits](https://openrouter.ai/docs/api-reference/limits)). OpenSwarm stays under the per-minute limit and checks your daily quota before it starts.

## Good to know

- **Privacy:** free providers may log prompts. Do not send secrets or private code.
- **Accuracy:** free models make mistakes. Check a reported bug before you act on it.
- **Speed:** free models are often busy or slow. Short tasks take a minute or so, but reviewing a 10-file project took 26 minutes in one real run. A call with no answer after 5 minutes moves on to the next model.
- **Large projects:** each worker takes up to 400,000 characters. Files that do not fit are cut or skipped, with a message, so use more workers.
- **Free models change:** if the built-in ones disappear, pick others from `python swarm.py models`.

## Tests

```sh
python -m unittest
```

The tests use a local server, so they need no key and no network.

## License

[MIT](LICENSE)
