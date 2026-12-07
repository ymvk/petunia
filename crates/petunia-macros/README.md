# petunia-macros

Procedural macros for petunia: `x86_v3_copy!` compiles some of a crate's modules a second time for x86-64-v3 and runs that copy on a CPU that has it.

It exists for petunia's own crates; its API may change between releases.

## Dependencies

`proc-macro2`, `quote` and `syn`.
