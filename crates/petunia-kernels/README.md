# petunia-kernels

Platform kernels for petunia, each behind a safe function with a portable fallback. They cover vector byte swaps, byte and bit shuffles, Adler-32, reads into uninitialised buffers, LZ4, BloscLZ and Snappy block decoders, a thread pool kept between calls, and large buffers that ask the system for large pages.

It exists for petunia's own crates; its API may change between releases.

## Dependencies

None.
