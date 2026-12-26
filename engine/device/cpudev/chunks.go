package cpudev

// MaxHostPrefillChunk is the rows a prompt chunk carries on the CPU device
// where the caller pins none (engine.WithPrefillChunk): a default, not a
// limit. The only width a form requires is a multiple of 32, the widest tile
// the GEMM forms offer, so a pin above this is honoured and its forms are
// composed for it (cpudev.Exec.ChunkRows). Wider buys a weight pass a chunk
// and costs scratch in proportion, because an attention's scores are rows by
// heads by the context's keys (cpudev.ownOffHeap).
const MaxHostPrefillChunk = 512
