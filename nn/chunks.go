package nn

// MaxHostPrefillChunk is the rows a prompt chunk carries on the CPU device
// where the caller pins none (engine.WithPrefillChunk): a default, not a
// limit. The only width a form requires is a multiple of 32, the widest tile
// the GEMM forms offer, so a pin above this is honoured and its forms are
// composed for it (cpudev.Exec.ChunkRows). Wider buys a weight pass a chunk
// and costs scratch in proportion, because an attention's scores are rows by
// heads by the context's keys (cpudev.ownOffHeap).
const MaxHostPrefillChunk = 512

// MaxPrefillChunk is the narrower sub-chunk a device that cannot hold its
// wide scratch takes (gpu.Layers).
const MaxPrefillChunk = 128

// MaxDevicePrefillChunk is the widest chunk a device's batched prefill takes in
// one submission: every chunk re-reads the weights and ends in a host round
// trip, so fewer, wider chunks pay. A device that cannot hold the scratch for
// it runs narrower sub-chunks (gpu.Layers).
const MaxDevicePrefillChunk = 512

// MaxStreamedPrefillChunk is the widest chunk the engine hands a device
// whose blocks stream their experts through a page space: a block takes
// the chunk's rows in pieces one after another, so the experts its rows
// select are brought to the card once for the chunk and not once a piece. A
// chunk wider than the experts' union buys no fewer bytes, and costs the
// host a residual of its rows.
const MaxStreamedPrefillChunk = 4096
