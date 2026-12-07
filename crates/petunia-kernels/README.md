# petunia-kernels

Platform kernels for petunia, each behind a safe function with a portable fallback: vector byte swaps, byte and bit shuffles, Adler-32, reads into uninitialised buffers, an LZ4 block decoder, and a thread pool kept between calls.

It exists for petunia's own crates; its API may change between releases.

## Dependencies

None.
