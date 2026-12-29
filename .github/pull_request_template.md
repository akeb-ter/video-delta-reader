## Summary
<!-- Briefly describe what this PR changes and why. -->

## Checklist
- [ ] `cargo fmt --all -- --check` passes
- [ ] `cargo clippy --all-targets -- -D warnings` passes
- [ ] `cargo test --all-targets` passes
- [ ] Updated `SKILL.md` / `README.md` if CLI flags or JSON schema changed
- [ ] Checked token/accuracy impact via `benches/token_compare.py` (if delta or inspect logic changed)
