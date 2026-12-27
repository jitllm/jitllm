package nn

// MaxDevicePrefillChunk is the most rows one step carries, every run's tokens
// together, and the widest chunk a card's batched prefill takes in one
// submission: every chunk re-reads the weights and ends in a host round
// trip, so fewer, wider chunks pay. A device that cannot hold the scratch for
// it runs narrower sub-chunks (gpu.Layers); a StepRuns over more goes one
// instance after another.
const MaxDevicePrefillChunk = 512
