# Local Code Generator

A local-first coding assistant that uses [Ollama](https://ollama.com/) to generate code inside a workspace. Prompts and workspace context are sent only to a loopback Ollama server; no cloud model API is used. Sample enterprise-style customer and order data is under `examples/mock_data/` and contains synthetic records only.

## Requirements

- Python 3.10 or later (standard library only)
- Ollama installed and running locally
- A coding model downloaded before working offline

For example, download the default model while online:

```powershell
ollama pull qwen2.5-coder:7b
```

Once the model is available locally, generation works without internet access:

```powershell
python -m codegen_agent "Create a Python report of completed order totals by customer" --workspace .
```

Preview a proposed change without writing it:

```powershell
python -m codegen_agent "Add a SQL query for monthly completed sales" --workspace . --dry-run
```

The agent reads a bounded set of text files from the chosen workspace. It skips common dependency/build directories, hidden Git data, SSH directories, environment files, and common private-key/credential files. Generated paths are validated and confined to the workspace. It does not execute generated code or tests.

## Git workflow

Applying generated changes does not commit or push by default. To commit generated files, add `--commit`. To commit and push them, add `--push`; this pushes the current feature branch to `origin` and refuses to push from `main` or `master`. The Git index must be clean so unrelated staged changes are not included.

```powershell
git switch -c ai/generated-report
python -m codegen_agent "Add a monthly sales report" --workspace . --push
```

Review generated code before using it. Pushing requires network access and a configured Git remote and credentials; only model inference and workspace processing are offline.

## Tests

```powershell
python -m unittest discover -s tests
```
