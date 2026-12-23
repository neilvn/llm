# llm

A minimal, dependency-free character-level GPT built from scratch in Pryst (no external AI libraries).

## Layout

- `matrix.pryst` — flat row-major `Matrix` and basic ops (`matmul`, `transpose`, `add`, `sub`, `mul`, `scale`, `relu`, `zeros`, `get`)
- `layers.pryst` — reusable neural-net helpers (`random_matrix`, `relu_backward`, `sum_rows`)
- `main.pryst` — entry point
- `tests/` — milestone-only test harnesses (e.g. `tests/xor.pryst`), symlinked to root modules
- `data/input.txt` — Tiny Shakespeare dataset (downloaded, gitignored; see `LEARN.md` Step 1)

## Run

Always run from the repo root — `read_file()` paths are relative to the working directory.

```sh
pryst run main.pryst --release
```

To run the XOR test:

```sh
pryst run tests/xor.pryst --release
```
