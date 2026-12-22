# llm

A minimal, dependency-free character-level GPT built from scratch in Pryst (no external AI libraries).

## Layout

- `matrix.pryst` — flat row-major `Matrix` and basic ops (`matmul`, `transpose`, `add`, `sub`, `scale`, `relu`, `zeros`, `get`)
- `layers.pryst` — reusable neural-net helpers (`random_matrix`, `relu_backward`, `sum_rows`)
- `main.pryst` — entry point
- `tests/` — milestone-only test harnesses (e.g. `tests/xor.pryst`), symlinked to root modules
- `PLAN.md` — architecture spec and milestone status

## Run

```sh
pryst run main.pryst --release
```

To run the XOR test:

```sh
cd tests && pryst run xor.pryst --release
```
